package scheduler

import (
	"context"
	"sync"
	"testing"
	"time"
)

func TestLowLoadBypassesCoalescingWithZeroWait(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CoalesceMaxWait = 180 * time.Millisecond
	cfg.CoalesceMinInFlight = 8
	s := New([]string{"http://r0", "http://r1"}, cfg)
	s.MarkPrefixWarm(0, "shared-pfx")
	s.MarkPrefixWarm(1, "shared-pfx")

	start := time.Now()
	lease, err := s.Acquire(context.Background(), Request{PrefixKey: "shared-pfx"})
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	defer s.Release(lease, true)
	if lease.Coalesced {
		t.Fatalf("expected low-load request to bypass coalescing")
	}
	if elapsed > 30*time.Millisecond {
		t.Fatalf("expected ~0ms bypass wait, got %v", elapsed)
	}
	if got := s.Snapshot().LowLoadBypasses; got != 1 {
		t.Fatalf("expected 1 low-load bypass, got %d", got)
	}
}

func TestLongPrefixAffinityIgnoresTransientWaitingQueue(t *testing.T) {
	cfg := DefaultConfig()
	s := New([]string{"http://r0", "http://r1"}, cfg)
	s.MarkPrefixWarm(0, "doc-64k-a")
	// Simulate transient engine Waiting==1 on replica 0 with equal InFlight.
	s.UpdateReportedQueue(0, 1)
	s.UpdateReportedQueue(1, 0)

	lease, err := s.Acquire(context.Background(), Request{
		PrefixKey:     "doc-64k-a",
		IsLongContext: true,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	defer s.Release(lease, true)
	if lease.BackendIndex != 0 {
		t.Fatalf("expected sticky routing to warm replica 0 despite transient queue, got replica %d", lease.BackendIndex)
	}
}

func TestTieredAdmissionCapsLongContextAt36WhileAllowing48SharedPrefix(t *testing.T) {
	cfg := DefaultConfig()
	cfg.MaxSlotsPerBackend = 48
	cfg.LongContextSlotCap = 36
	cfg.CoalesceMaxWait = 0
	s := New([]string{"http://r0"}, cfg)

	leases := make([]*Lease, 0, 48)
	for i := 0; i < 36; i++ {
		l, err := s.Acquire(context.Background(), Request{IsLongContext: true})
		if err != nil {
			t.Fatalf("long-context slot %d failed: %v", i, err)
		}
		leases = append(leases, l)
	}

	// 37th long-context request must be gated.
	if _, err := s.Acquire(context.Background(), Request{IsLongContext: true}); err != ErrCapacityFull {
		t.Fatalf("expected ErrCapacityFull at 37th long-context request, got %v", err)
	}

	// Shared-prefix short requests can still use slots 37..48.
	for i := 36; i < 48; i++ {
		l, err := s.Acquire(context.Background(), Request{PrefixKey: "hot-shared"})
		if err != nil {
			t.Fatalf("shared-prefix slot %d failed: %v", i, err)
		}
		leases = append(leases, l)
	}
	if _, err := s.Acquire(context.Background(), Request{PrefixKey: "hot-shared"}); err != ErrCapacityFull {
		t.Fatalf("expected ErrCapacityFull at 49th request, got %v", err)
	}
	for _, l := range leases {
		s.Release(l, false)
	}
}

func TestCoalesceBeforeRoutePairsAtomicallyToLighterReplica(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CoalesceMaxWait = 200 * time.Millisecond
	cfg.CoalesceMinInFlight = 2
	s := New([]string{"http://r0", "http://r1"}, cfg)
	s.MarkPrefixWarm(0, "dual-hot")
	s.MarkPrefixWarm(1, "dual-hot")

	// Seed uneven load: r0 has 3 in-flight, r1 has 1 in-flight (total 4 >= min 2).
	seed := make([]*Lease, 0, 4)
	for i := 0; i < 4; i++ {
		l, err := s.Acquire(context.Background(), Request{})
		if err != nil {
			t.Fatalf("seed failed: %v", err)
		}
		seed = append(seed, l)
	}
	// Add 2 more onto r0 explicitly via prefix affinity so r0=4, r1=2.
	s.MarkPrefixWarm(0, "only-r0")
	for i := 0; i < 2; i++ {
		l, err := s.Acquire(context.Background(), Request{PrefixKey: "only-r0"})
		if err != nil {
			t.Fatalf("seed r0 failed: %v", err)
		}
		seed = append(seed, l)
	}
	defer func() {
		for _, l := range seed {
			s.Release(l, false)
		}
	}()

	var wg sync.WaitGroup
	results := make([]*Lease, 2)
	errs := make([]error, 2)
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			results[idx], errs[idx] = s.Acquire(context.Background(), Request{PrefixKey: "dual-hot"})
		}(i)
	}
	wg.Wait()

	for i := 0; i < 2; i++ {
		if errs[i] != nil {
			t.Fatalf("pair member %d error: %v", i, errs[i])
		}
		defer s.Release(results[i], true)
		if !results[i].Coalesced {
			t.Fatalf("expected pair member %d to be coalesced", i)
		}
		if results[i].BackendIndex != 1 {
			t.Fatalf("expected pair to route atomically to lighter replica 1, got %d", results[i].BackendIndex)
		}
	}
	if got := s.Snapshot().CoalescedPairs; got != 1 {
		t.Fatalf("expected 1 coalesced pair, got %d", got)
	}
}

func TestCoalesceSplits1Plus1WhenEachReplicaHasOneSlotLeft(t *testing.T) {
	cfg := DefaultConfig()
	cfg.MaxSlotsPerBackend = 3
	cfg.LongContextSlotCap = 3
	cfg.CoalesceMaxWait = 200 * time.Millisecond
	cfg.CoalesceMinInFlight = 2
	s := New([]string{"http://r0", "http://r1"}, cfg)
	s.MarkPrefixWarm(0, "dual-hot")
	s.MarkPrefixWarm(1, "dual-hot")

	// Fill 2/3 slots on each replica -> each replica has exactly 1 free slot left.
	seed := make([]*Lease, 0, 4)
	for i := 0; i < 4; i++ {
		l, err := s.Acquire(context.Background(), Request{})
		if err != nil {
			t.Fatalf("seed %d failed: %v", i, err)
		}
		seed = append(seed, l)
	}
	defer func() {
		for _, l := range seed {
			s.Release(l, false)
		}
	}()

	var wg sync.WaitGroup
	results := make([]*Lease, 2)
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			l, err := s.Acquire(context.Background(), Request{PrefixKey: "dual-hot"})
			if err != nil {
				t.Errorf("split acquire %d failed: %v", idx, err)
				return
			}
			results[idx] = l
		}(i)
	}
	wg.Wait()
	defer s.Release(results[0], false)
	defer s.Release(results[1], false)

	if results[0].BackendIndex == results[1].BackendIndex {
		t.Fatalf("expected 1+1 split across replicas, both landed on %d", results[0].BackendIndex)
	}
	if got := s.Snapshot().CoalescedSplits; got != 1 {
		t.Fatalf("expected 1 coalesced split, got %d", got)
	}
}

func TestCoalesceSingleTimeoutAndContextCancel(t *testing.T) {
	cfg := DefaultConfig()
	cfg.CoalesceMaxWait = 35 * time.Millisecond
	cfg.CoalesceMinInFlight = 1
	s := New([]string{"http://r0", "http://r1"}, cfg)
	s.MarkPrefixWarm(0, "dual-hot")
	s.MarkPrefixWarm(1, "dual-hot")

	hold, err := s.Acquire(context.Background(), Request{})
	if err != nil {
		t.Fatalf("hold failed: %v", err)
	}
	defer s.Release(hold, false)

	// 1. Lone request flushes cleanly on window expiry.
	l, err := s.Acquire(context.Background(), Request{PrefixKey: "dual-hot"})
	if err != nil {
		t.Fatalf("lone acquire failed: %v", err)
	}
	s.Release(l, true)
	if got := s.Snapshot().CoalescedSingleTimeouts; got != 1 {
		t.Fatalf("expected 1 single timeout, got %d", got)
	}

	// 2. Cancelled context removes waiter without leaking.
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	if _, err := s.Acquire(ctx, Request{PrefixKey: "dual-hot"}); err == nil {
		t.Fatalf("expected context deadline exceeded error")
	}
}

func TestRetiredTimerDoesNotFlushNextPair(t *testing.T) {
	s := New([]string{"a", "b"}, DefaultConfig())
	old := &prefixQueue{}
	next := &prefixQueue{waiters: []*waiter{{ch: make(chan waiterResult, 1)}}}
	s.queues["p"] = next
	s.flushPrefixQueue("p", old)
	if s.queues["p"] != next || s.Snapshot().TotalDispatched != 0 {
		t.Fatal("retired timer touched a later pair")
	}
}

// Simulate the worst replay ordering, with all 36 A documents arriving before B.
func TestReorderedLongTokenReplay(t *testing.T) {
	s := New([]string{"http://a", "http://b"}, DefaultConfig())
	for i := 0; i < 72; i++ {
		s.MarkPrefixWarm(i/36, string(rune(i+65)))
	}
	for i := 0; i < 72; i++ {
		req := Request{PrefixKey: string(rune(i + 65)), IsLongContext: true, ExactTokenPrefix: true}
		lease, err := s.Acquire(context.Background(), req)
		if err != nil || lease.BackendIndex != i/36 {
			t.Fatalf("document %d lost its warm replica: %+v, %v", i, lease, err)
		}
		defer s.Release(lease, true)
	}
	if _, err := s.Acquire(context.Background(), Request{IsLongContext: true, ExactTokenPrefix: true, PrefixKey: "A"}); err != ErrCapacityFull {
		t.Fatalf("long cap bypassed: %v", err)
	}
}
