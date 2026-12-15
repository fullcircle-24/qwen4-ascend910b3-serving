package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"time"

	"github.com/fullcircle-24/qwen4-ascend910b3-serving/router/internal/scheduler"
)

type chatPayload struct {
	Model     string
	CacheSalt string `json:"cache_salt"`
	Messages  []struct {
		Role    string `json:"role"`
		Content any    `json:"content"`
	} `json:"messages"`
	Prompt json.RawMessage `json:"prompt"`
}

// Routing hints are estimates. They never change the request sent to vLLM.
func extractRoutingHints(body []byte, longContextBytes int) scheduler.Request {
	req := scheduler.Request{IsLongContext: len(body) >= longContextBytes}
	var p chatPayload
	if json.Unmarshal(body, &p) != nil {
		return req
	}
	var prefix string
	switch {
	case len(p.Messages) > 0:
		// A short system header is common across unrelated long documents.
		// Include the beginning of the document in that case.
		var text strings.Builder
		for _, m := range p.Messages {
			content, ok := m.Content.(string)
			if !ok {
				return req
			}
			text.WriteString(m.Role)
			text.WriteByte(0)
			text.WriteString(content[:min(len(content), 4096)])
			text.WriteByte(0)
			if text.Len() >= 4096 || (!req.IsLongContext && len(content) >= 256) {
				break
			}
		}
		if text.Len() >= 256 {
			prefix = "chat:" + text.String()
		}
	case len(p.Prompt) > 0 && p.Prompt[0] == '[':
		var ids []int
		if json.Unmarshal(p.Prompt, &ids) != nil {
			return req
		}
		req.IsLongContext = len(ids) >= 32768
		n := min(len(ids)/1152*1152, 64512)
		if n > 0 {
			data, _ := json.Marshal(ids[:n])
			prefix = "ids:" + string(data)
			req.ExactTokenPrefix = true
		}
	default:
		var prompt string
		if json.Unmarshal(p.Prompt, &prompt) == nil && len(prompt) >= 256 {
			prefix = "text:" + prompt[:min(len(prompt), 4096)]
		}
	}
	if prefix != "" {
		data, _ := json.Marshal([3]string{p.Model, p.CacheSalt, prefix})
		sum := sha256.Sum256(data)
		req.PrefixKey = hex.EncodeToString(sum[:16])
	}
	return req
}

func main() {
	listenAddr := flag.String("listen", "127.0.0.1:8000", "HTTP listen address")
	backendsFlag := flag.String("backends", "http://127.0.0.1:18001,http://127.0.0.1:18002", "Comma-separated backend URLs")
	maxSlots := flag.Int("max-slots-per-backend", 48, "Maximum concurrent requests per replica")
	longCap := flag.Int("long-context-slot-cap", 36, "Slot cap per replica for independent long-context requests")
	longBytes := flag.Int("long-context-bytes", 96*1024, "JSON body byte threshold for text requests")
	coalesceWindow := flag.Duration("coalesce-window", 180*time.Millisecond, "Shared-prefix coalescing window (p2-180)")
	coalesceMinInFlight := flag.Int("coalesce-min-inflight", 8, "Minimum total in-flight requests to enable coalescing")
	flag.Parse()
	if *longCap < 1 || *longCap > *maxSlots || *longBytes < 1 || *coalesceWindow < 0 || *coalesceMinInFlight < 0 {
		log.Fatal("invalid admission or coalescing limits")
	}

	rawURLs := strings.Split(*backendsFlag, ",")
	urls := make([]string, 0, len(rawURLs))
	proxies := make([]*httputil.ReverseProxy, 0, len(rawURLs))
	for _, raw := range rawURLs {
		u := strings.TrimSpace(raw)
		if u == "" {
			continue
		}
		parsed, err := url.Parse(u)
		if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Hostname() == "" || parsed.User != nil || parsed.RawQuery != "" || parsed.Fragment != "" {
			log.Fatal("expected an HTTP(S) backend without credentials, query or fragment")
		}
		urls = append(urls, u)
		proxies = append(proxies, httputil.NewSingleHostReverseProxy(parsed))
	}
	if len(urls) == 0 {
		log.Fatal("at least one backend URL is required")
	}

	cfg := scheduler.DefaultConfig()
	cfg.MaxSlotsPerBackend = *maxSlots
	cfg.LongContextSlotCap = *longCap
	cfg.CoalesceMaxWait = *coalesceWindow
	cfg.CoalesceMinInFlight = *coalesceMinInFlight
	sched := scheduler.New(urls, cfg)

	srv := &http.Server{
		Addr:              *listenAddr,
		Handler:           newHandler(sched, proxies, *longBytes),
		ReadHeaderTimeout: 10 * time.Second,
	}
	log.Printf("cache-aware coalescing router listening on %s with %d backends (slots=%d, long_cap=%d, window=%v)",
		*listenAddr, len(urls), cfg.MaxSlotsPerBackend, cfg.LongContextSlotCap, cfg.CoalesceMaxWait)
	log.Fatal(srv.ListenAndServe())
}

// An OpenAI client may close immediately after [DONE], before the proxy
// finishes reading HTTP trailers. Track that upstream signal across reads.
// Keep only a short line prefix. Never buffer a stream or log model output.
type eventStream struct {
	io.ReadCloser
	line [32]byte
	used int
	done bool
}

func (s *eventStream) Read(buf []byte) (int, error) {
	n, err := s.ReadCloser.Read(buf)
	chunk := buf[:n]
	for len(chunk) > 0 && !s.done {
		end := bytes.IndexByte(chunk, '\n')
		if end < 0 {
			s.used += copy(s.line[s.used:], chunk)
			break
		}
		s.used += copy(s.line[s.used:], chunk[:end])
		if s.used < len(s.line) {
			line := bytes.TrimSpace(s.line[:s.used])
			if data, ok := bytes.CutPrefix(line, []byte("data:")); ok {
				s.done = bytes.Equal(bytes.TrimSpace(data), []byte("[DONE]"))
			}
		}
		s.used = 0
		chunk = chunk[end+1:]
	}
	return n, err
}

func newHandler(sched *scheduler.Scheduler, proxies []*httputil.ReverseProxy, longBytes int) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok\n"))
	})
	mux.HandleFunc("/metrics", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(sched.Snapshot())
	})
	proxy := func(w http.ResponseWriter, r *http.Request) {
		var body []byte
		if r.Body != nil {
			var err error
			body, err = io.ReadAll(http.MaxBytesReader(w, r.Body, 16<<20))
			_ = r.Body.Close()
			if err != nil {
				if _, ok := err.(*http.MaxBytesError); ok {
					http.Error(w, "request exceeds 16 MiB", http.StatusRequestEntityTooLarge)
					return
				}
				http.Error(w, "failed to read request body", http.StatusBadRequest)
				return
			}
			r.Body = io.NopCloser(bytes.NewReader(body))
			r.ContentLength = int64(len(body))
		}

		reqHints := extractRoutingHints(body, longBytes)
		lease, err := sched.Acquire(r.Context(), reqHints)
		if err != nil {
			status := http.StatusServiceUnavailable
			if err == scheduler.ErrCapacityFull {
				status = http.StatusTooManyRequests
			}
			http.Error(w, err.Error(), status)
			return
		}
		success := false
		var stream *eventStream
		defer func() {
			if stream != nil {
				success = stream.done
			}
			sched.Release(lease, success)
		}()
		backend := *proxies[lease.BackendIndex]
		status := 0
		backend.ModifyResponse = func(resp *http.Response) error {
			status = resp.StatusCode
			if status >= 200 && status < 300 && strings.HasPrefix(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream") {
				stream = &eventStream{ReadCloser: resp.Body}
				resp.Body = stream
			}
			return nil
		}
		backend.ServeHTTP(w, r)
		success = status >= 200 && status < 300 && r.Context().Err() == nil
	}
	mux.HandleFunc("POST /v1/chat/completions", proxy)
	mux.HandleFunc("POST /v1/completions", proxy)
	mux.HandleFunc("GET /v1/models", proxy)
	return mux
}
