package scheduler

import (
	"context"
	"errors"
	"sync"
	"time"
)

var (
	// ErrNoHealthyBackend indicates no replica is currently marked healthy.
	ErrNoHealthyBackend = errors.New("no healthy backend available")
	// ErrCapacityFull indicates all eligible replicas are at their slot cap.
	ErrCapacityFull = errors.New("all eligible backends at capacity")
)

// Config controls cache-aware routing, tiered admission, and shared-prefix coalescing.
type Config struct {
	MaxSlotsPerBackend      int
	LongContextSlotCap      int
	MaxAffinityInFlightSkew int
	CoalescePairSize        int
	CoalesceMaxWait         time.Duration
	CoalesceMinInFlight     int
	PrefixTTL               time.Duration
}

// DefaultConfig provides reference parameters (p2-180 + 36/48 tiered caps).
func DefaultConfig() Config {
	return Config{
		MaxSlotsPerBackend:      48,
		LongContextSlotCap:      36,
		MaxAffinityInFlightSkew: 4,
		CoalescePairSize:        2,
		CoalesceMaxWait:         180 * time.Millisecond,
		CoalesceMinInFlight:     8,
		PrefixTTL:               30 * time.Minute,
	}
}

// Request describes scheduling-relevant attributes extracted from an incoming API request.
type Request struct {
	PrefixKey        string
	IsLongContext    bool
	ExactTokenPrefix bool
}

// Lease represents an admitted slot on a specific backend replica.
type Lease struct {
	BackendIndex int
	BackendURL   string
	PrefixKey    string
	LongContext  bool
	Coalesced    bool
	WaitDuration time.Duration
	released     bool
}

// Metrics captures scheduler counters for observability and testing.
type Metrics struct {
	TotalDispatched         int64 `json:"total_dispatched"`
	CoalescedPairs          int64 `json:"coalesced_pairs"`
	CoalescedSplits         int64 `json:"coalesced_splits"`
	CoalescedSingleTimeouts int64 `json:"coalesced_single_timeouts"`
	LowLoadBypasses         int64 `json:"low_load_bypasses"`
	AffinityHits            int64 `json:"affinity_hits"`
}

type replica struct {
	index         int
	url           string
	healthy       bool
	inFlight      int
	longInFlight  int
	reportedQueue int
	warmPrefixes  map[string]time.Time
}

type waiter struct {
	req   Request
	start time.Time
	ch    chan waiterResult
}

type waiterResult struct {
	lease *Lease
	err   error
}

type prefixQueue struct {
	waiters []*waiter
	timer   *time.Timer
}

// Scheduler coordinates dual-replica (or N-replica) cache-aware routing and
// Shared-Prefix Coalesce-Before-Route (p2-180).
type Scheduler struct {
	mu       sync.Mutex
	cfg      Config
	replicas []*replica
	queues   map[string]*prefixQueue
	rrCursor int
	metrics  Metrics
	nowFn    func() time.Time
}

// New creates a Scheduler for the given backend URLs.
func New(urls []string, cfg Config) *Scheduler {
	if cfg.MaxSlotsPerBackend <= 0 {
		cfg.MaxSlotsPerBackend = 48
	}
	if cfg.LongContextSlotCap <= 0 || cfg.LongContextSlotCap > cfg.MaxSlotsPerBackend {
		cfg.LongContextSlotCap = cfg.MaxSlotsPerBackend
	}
	if cfg.CoalescePairSize <= 0 {
		cfg.CoalescePairSize = 2
	}
	if cfg.PrefixTTL <= 0 {
		cfg.PrefixTTL = 30 * time.Minute
	}
	reps := make([]*replica, len(urls))
	for i, u := range urls {
		reps[i] = &replica{
			index:        i,
			url:          u,
			healthy:      true,
			warmPrefixes: make(map[string]time.Time),
		}
	}
	return &Scheduler{
		cfg:      cfg,
		replicas: reps,
		queues:   make(map[string]*prefixQueue),
		nowFn:    time.Now,
	}
}

// SetBackendHealth marks a replica healthy or drained.
func (s *Scheduler) SetBackendHealth(idx int, healthy bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if idx >= 0 && idx < len(s.replicas) {
		s.replicas[idx].healthy = healthy
		if !healthy {
			clear(s.replicas[idx].warmPrefixes)
		}
	}
}

// UpdateReportedQueue records the latest engine waiting-queue observation for tie-breaking.
// Note: transient Waiting == 1 does NOT override sticky long-prefix affinity.
func (s *Scheduler) UpdateReportedQueue(idx int, waiting int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if idx >= 0 && idx < len(s.replicas) {
		s.replicas[idx].reportedQueue = waiting
	}
}

// MarkPrefixWarm records that replica idx holds KV blocks for prefixKey.
func (s *Scheduler) MarkPrefixWarm(idx int, prefixKey string) {
	if prefixKey == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if idx >= 0 && idx < len(s.replicas) {
		s.markWarmLocked(s.replicas[idx], prefixKey)
	}
}

// Snapshot returns a copy of current scheduler metrics.
func (s *Scheduler) Snapshot() Metrics {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.metrics
}

// Acquire admits a request to a replica, optionally coalescing dual-warm shared-prefix
// arrivals before replica selection when total load is at or above CoalesceMinInFlight.
func (s *Scheduler) Acquire(ctx context.Context, req Request) (*Lease, error) {
	start := s.nowFn()
	s.mu.Lock()
	if s.shouldCoalesceLocked(req) {
		w := &waiter{
			req:   req,
			start: start,
			ch:    make(chan waiterResult, 1),
		}
		q, exists := s.queues[req.PrefixKey]
		if !exists {
			q = &prefixQueue{}
			s.queues[req.PrefixKey] = q
		}
		q.waiters = append(q.waiters, w)

		if len(q.waiters) >= s.cfg.CoalescePairSize {
			if q.timer != nil {
				q.timer.Stop()
				q.timer = nil
			}
			pair := q.waiters[:s.cfg.CoalescePairSize]
			q.waiters = q.waiters[s.cfg.CoalescePairSize:]
			if len(q.waiters) == 0 {
				delete(s.queues, req.PrefixKey)
			}
			s.dispatchPairLocked(pair)
		} else if q.timer == nil {
			prefix := req.PrefixKey
			q.timer = time.AfterFunc(s.cfg.CoalesceMaxWait, func() {
				s.flushPrefixQueue(prefix, q)
			})
		}
		s.mu.Unlock()

		select {
		case res := <-w.ch:
			return res.lease, res.err
		case <-ctx.Done():
			if s.cancelWaiter(req.PrefixKey, w) {
				return nil, ctx.Err()
			}
			// Waiter was already dispatched right as ctx expired; release cleanly.
			res := <-w.ch
			if res.lease != nil {
				s.Release(res.lease, false)
			}
			return nil, ctx.Err()
		}
	}

	if req.PrefixKey != "" && !req.IsLongContext && s.cfg.CoalesceMaxWait > 0 && s.totalInFlightLocked() < s.cfg.CoalesceMinInFlight {
		s.metrics.LowLoadBypasses++
	}
	lease, err := s.assignSingleLocked(req, false, 0)
	s.mu.Unlock()
	return lease, err
}

// Release frees an admitted slot and optionally refreshes prefix warmth.
func (s *Scheduler) Release(lease *Lease, markWarm bool) {
	if lease == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if lease.released {
		return
	}
	lease.released = true
	if lease.BackendIndex >= 0 && lease.BackendIndex < len(s.replicas) {
		r := s.replicas[lease.BackendIndex]
		if r.inFlight > 0 {
			r.inFlight--
		}
		if lease.LongContext && r.longInFlight > 0 {
			r.longInFlight--
		}
		if markWarm && r.healthy && lease.PrefixKey != "" {
			s.markWarmLocked(r, lease.PrefixKey)
		}
	}
}

func (s *Scheduler) cancelWaiter(prefix string, target *waiter) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	q, ok := s.queues[prefix]
	if !ok {
		return false
	}
	for i, w := range q.waiters {
		if w == target {
			q.waiters = append(q.waiters[:i], q.waiters[i+1:]...)
			if len(q.waiters) == 0 {
				if q.timer != nil {
					q.timer.Stop()
				}
				delete(s.queues, prefix)
			}
			return true
		}
	}
	return false
}

func (s *Scheduler) flushPrefixQueue(prefix string, expected *prefixQueue) {
	s.mu.Lock()
	defer s.mu.Unlock()
	q, ok := s.queues[prefix]
	// Stop may race with an already running timer for a previous pair.
	if !ok || q != expected || len(q.waiters) == 0 {
		return
	}
	waiters := q.waiters
	delete(s.queues, prefix)
	now := s.nowFn()
	for _, w := range waiters {
		lease, err := s.assignSingleLocked(w.req, false, now.Sub(w.start))
		if err == nil {
			s.metrics.CoalescedSingleTimeouts++
		}
		w.ch <- waiterResult{lease: lease, err: err}
	}
}

func (s *Scheduler) dispatchPairLocked(pair []*waiter) {
	now := s.nowFn()
	// Prefer assigning the whole pair atomically to the lightest replica with >= len(pair) free slots.
	best := -1
	for i, r := range s.replicas {
		if !r.healthy {
			continue
		}
		if !s.isWarmLocked(r, pair[0].req.PrefixKey) || s.freeSlotsLocked(r, false) < len(pair) {
			continue
		}
		if best == -1 || s.isLighterLocked(r, s.replicas[best]) {
			best = i
		}
	}

	if best != -1 {
		r := s.replicas[best]
		s.metrics.CoalescedPairs++
		for _, w := range pair {
			lease := s.commitLeaseLocked(r, w.req, true, now.Sub(w.start))
			w.ch <- waiterResult{lease: lease}
		}
		return
	}

	// Fallback: split 1+1 across replicas when no single replica has 2 free slots remaining.
	s.metrics.CoalescedSplits++
	for _, w := range pair {
		lease, err := s.assignSingleLocked(w.req, false, now.Sub(w.start))
		w.ch <- waiterResult{lease: lease, err: err}
	}
}

func (s *Scheduler) shouldCoalesceLocked(req Request) bool {
	if s.cfg.CoalesceMaxWait <= 0 || s.cfg.CoalescePairSize < 2 {
		return false
	}
	if req.PrefixKey == "" || req.IsLongContext {
		return false
	}
	if s.totalInFlightLocked() < s.cfg.CoalesceMinInFlight {
		return false
	}
	// Coalesce-Before-Route only applies when >= 2 healthy replicas are already warm for this prefix.
	warmHealthy := 0
	for _, r := range s.replicas {
		if r.healthy && s.isWarmLocked(r, req.PrefixKey) {
			warmHealthy++
		}
	}
	return warmHealthy >= 2
}

func (s *Scheduler) assignSingleLocked(req Request, coalesced bool, wait time.Duration) (*Lease, error) {
	healthyCount := 0
	for _, r := range s.replicas {
		if r.healthy {
			healthyCount++
		}
	}
	if healthyCount == 0 {
		return nil, ErrNoHealthyBackend
	}

	// Long token-ID prefixes have an exact block key. A shuffled replay can
	// arrive one replica at a time, so do not let transient skew override
	// that key. Keep weaker text hints bounded by the ordinary skew limit.
	lightest := -1
	for i, r := range s.replicas {
		if !r.healthy || s.freeSlotsLocked(r, req.IsLongContext) <= 0 {
			continue
		}
		if lightest == -1 || s.isLighterLocked(r, s.replicas[lightest]) {
			lightest = i
		}
	}
	if lightest == -1 {
		return nil, ErrCapacityFull
	}

	if req.PrefixKey != "" {
		bestWarm := -1
		for i, r := range s.replicas {
			if !r.healthy || s.freeSlotsLocked(r, req.IsLongContext) <= 0 {
				continue
			}
			if !s.isWarmLocked(r, req.PrefixKey) {
				continue
			}
			if bestWarm == -1 || s.isLighterLocked(r, s.replicas[bestWarm]) {
				bestWarm = i
			}
		}
		if bestWarm != -1 {
			skew := s.replicas[bestWarm].inFlight - s.replicas[lightest].inFlight
			if (req.IsLongContext && req.ExactTokenPrefix) || skew <= s.cfg.MaxAffinityInFlightSkew {
				s.metrics.AffinityHits++
				return s.commitLeaseLocked(s.replicas[bestWarm], req, coalesced, wait), nil
			}
		}
	}

	return s.commitLeaseLocked(s.replicas[lightest], req, coalesced, wait), nil
}

func (s *Scheduler) commitLeaseLocked(r *replica, req Request, coalesced bool, wait time.Duration) *Lease {
	r.inFlight++
	if req.IsLongContext {
		r.longInFlight++
	}
	s.metrics.TotalDispatched++
	s.rrCursor = (r.index + 1) % len(s.replicas)
	return &Lease{
		BackendIndex: r.index,
		BackendURL:   r.url,
		PrefixKey:    req.PrefixKey,
		LongContext:  req.IsLongContext,
		Coalesced:    coalesced,
		WaitDuration: wait,
	}
}

func (s *Scheduler) freeSlotsLocked(r *replica, isLong bool) int {
	totalFree := s.cfg.MaxSlotsPerBackend - r.inFlight
	if !isLong {
		return totalFree
	}
	longFree := s.cfg.LongContextSlotCap - r.inFlight
	if longFree < totalFree {
		return longFree
	}
	return totalFree
}

// Bound the hint map even when every document has a unique prefix.
func (s *Scheduler) markWarmLocked(r *replica, key string) {
	const maxHints = 65536
	now := s.nowFn()
	if _, exists := r.warmPrefixes[key]; !exists && len(r.warmPrefixes) >= maxHints {
		// Hints are disposable. Eviction can cost affinity but never changes outputs.
		for k := range r.warmPrefixes {
			delete(r.warmPrefixes, k)
			break
		}
	}
	r.warmPrefixes[key] = now
}

func (s *Scheduler) isWarmLocked(r *replica, prefix string) bool {
	ts, ok := r.warmPrefixes[prefix]
	if !ok {
		return false
	}
	if s.nowFn().Sub(ts) > s.cfg.PrefixTTL {
		delete(r.warmPrefixes, prefix)
		return false
	}
	return true
}

func (s *Scheduler) isLighterLocked(a, b *replica) bool {
	// Live InFlight strictly dominates stale reportedQueue snapshots;
	// reportedQueue breaks exact InFlight ties only.
	if a.inFlight != b.inFlight {
		return a.inFlight < b.inFlight
	}
	if a.reportedQueue != b.reportedQueue {
		return a.reportedQueue < b.reportedQueue
	}
	return a.index == s.rrCursor
}

func (s *Scheduler) totalInFlightLocked() int {
	total := 0
	for _, r := range s.replicas {
		total += r.inFlight
	}
	return total
}
