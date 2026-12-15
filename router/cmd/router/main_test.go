package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"strings"
	"testing"

	"github.com/fullcircle-24/qwen4-ascend910b3-serving/router/internal/scheduler"
)

func TestIndependentDocumentsAndSharedPrefix(t *testing.T) {
	hint := func(model, system, doc string) scheduler.Request {
		b, _ := json.Marshal(map[string]any{"model": model, "messages": []map[string]string{
			{"role": "system", "content": system}, {"role": "user", "content": strings.Repeat(doc, 5000)},
		}})
		return extractRoutingHints(b, 4096)
	}
	a, b := hint("a", "short", "x"), hint("a", "short", "y")
	if !a.IsLongContext || a.PrefixKey == "" || a.PrefixKey == b.PrefixKey {
		t.Fatal("short header hid independent documents")
	}
	s := strings.Repeat("a", 5000)
	a, b = hint("a", s, "x"), hint("a", s, "y")
	if a.PrefixKey == "" || a.PrefixKey != b.PrefixKey || a.PrefixKey == hint("b", s, "x").PrefixKey {
		t.Fatal("bad shared or model key")
	}
}

func TestTokenIDPrefixBoundary(t *testing.T) {
	ids := make([]int, 65536)
	hint := func(salt string) scheduler.Request {
		b, _ := json.Marshal(map[string]any{"model": "a", "prompt": ids, "cache_salt": salt})
		return extractRoutingHints(b, 1<<20)
	}
	a := hint("one")
	ids[64512] = 5
	if a.PrefixKey == "" || !a.ExactTokenPrefix || !a.IsLongContext || a != hint("one") || a == hint("two") {
		t.Fatal("prefix boundary or salt ignored")
	}
	ids[64511] = 5
	if a == hint("one") {
		t.Fatal("last aligned token ignored")
	}
}

func TestProxyWarmthFollowsSuccess(t *testing.T) {
	var backends []*httputil.ReverseProxy
	var urls []string
	for _, status := range []int{429, 200} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, err := io.ReadAll(r.Body)
			if err != nil || !json.Valid(body) {
				t.Error("request body lost")
			}
			w.WriteHeader(status)
		}))
		defer srv.Close()
		u, err := url.Parse(srv.URL)
		if err != nil {
			t.Fatal(err)
		}
		urls = append(urls, srv.URL)
		backends = append(backends, httputil.NewSingleHostReverseProxy(u))
	}
	cfg := scheduler.DefaultConfig()
	cfg.MaxSlotsPerBackend = 1
	s := scheduler.New(urls, cfg)
	h := newHandler(s, backends, 8192)
	body, _ := json.Marshal(map[string]string{"prompt": strings.Repeat("z", 300)})
	for _, want := range []int{429, 200, 200} {
		r := httptest.NewRequest("POST", "/v1/completions", strings.NewReader(string(body)))
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != want {
			t.Fatalf("got HTTP %d, want %d", w.Code, want)
		}
	}
	if s.Snapshot().AffinityHits != 1 {
		t.Fatal("wrong success accounting")
	}
}
