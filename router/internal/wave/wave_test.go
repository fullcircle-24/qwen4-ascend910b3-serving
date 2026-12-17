package wave

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"
)

var policy = Config{Batch: 3, MaxUncached: 100, MaxWaitMS: 3000, MinInFlight: 1}

func gate(t *testing.T, cfg Config) *Gate {
	t.Helper()
	g, err := New(2, 5, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		g.mu.Lock()
		defer g.mu.Unlock()
		for i, c := range g.cards {
			if c.busy != 0 || c.pending != nil {
				t.Errorf("leaked card %d: %+v", i, c)
			}
		}
	})
	return g
}
func must(t *testing.T, g *Gate, i, miss int) Lease {
	t.Helper()
	l, err := g.Acquire(context.Background(), []Candidate{{i, miss}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(l.Release)
	return l
}

type result struct {
	l   Lease
	err error
}

func submit(ctx context.Context, g *Gate, opts ...Candidate) <-chan result {
	ch := make(chan result, 1)
	go func() {
		l, err := g.Acquire(ctx, opts)
		ch <- result{l, err}
	}()
	return ch
}
func get(t *testing.T, ch <-chan result, want error) Lease {
	t.Helper()
	select {
	case r := <-ch:
		if r.err == nil {
			t.Cleanup(r.l.Release)
		}
		if !errors.Is(r.err, want) {
			t.Fatalf("got %v, want %v", r.err, want)
		}
		return r.l
	case <-time.After(2 * time.Second):
		t.Fatal("blocked waiter")
	}
	return Lease{}
}

// Synchronize on the actual reservation, independent of goroutine start order.
func staged(t *testing.T, g *Gate, i, n int) {
	t.Helper()
	until := time.Now().Add(time.Second)
	for time.Now().Before(until) {
		g.mu.Lock()
		ok := g.cards[i].pending != nil && len(g.cards[i].pending.entries) == n
		g.mu.Unlock()
		if ok {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatalf("never reached %d pending on card %d", n, i)
}
func TestConfigAndBypass(t *testing.T) {
	for _, cfg := range []Config{{1, 100, 10, 1}, {3, 0, 10, 1}, {3, 10, 0, 1}, {3, 10, 60001, 1}, {3, 10, 10, 0}, {3, 10, 10, 3}} {
		if _, err := New(2, 5, cfg); !errors.Is(err, ErrConfig) {
			t.Error(cfg)
		}
	}
	if _, err := New(0, 5, policy); err != ErrConfig {
		t.Fatal(err)
	}
	g := gate(t, policy)
	for _, miss := range []int{10, 0, -1, 101} {
		l := must(t, g, 0, miss)
		if l.Wait != 0 || l.Size != 1 || l.ID != 0 || l.Reason != "bypass" {
			t.Fatal(l)
		}
	}
	if err := g.Reload(Config{}); err != nil {
		t.Fatal(err)
	}
	if l := must(t, g, 0, 10); l.Wait != 0 {
		t.Fatal(l)
	}
	if _, err := g.Acquire(context.Background(), []Candidate{{0, 0}, {2, 10}, {-1, 1}}); err != ErrCapacity {
		t.Fatal(err)
	}
}
func TestPlacementAndCount(t *testing.T) {
	g := gate(t, policy)
	for i := 0; i < 2; i++ {
		must(t, g, i, 0)
	}
	a := submit(context.Background(), g, Candidate{0, 10})
	staged(t, g, 0, 1)
	b := submit(context.Background(), g, Candidate{1, 10}, Candidate{0, 20})
	staged(t, g, 0, 2)
	c := submit(context.Background(), g, Candidate{1, 10}, Candidate{0, 30})
	id := uint64(0)
	for _, ch := range []<-chan result{a, b, c} {
		l := get(t, ch, nil)
		if l.Card != 0 || l.Size != 3 || l.Reason != "count" || l.Tokens != 60 || l.ID == 0 || id != 0 && id != l.ID {
			t.Fatal(l)
		}
		id = l.ID
	}
}
func TestPriorityAndBudget(t *testing.T) {
	g := gate(t, policy)
	must(t, g, 0, 0)
	must(t, g, 1, 0)
	a := submit(context.Background(), g, Candidate{0, 60})
	staged(t, g, 0, 1)
	b := submit(context.Background(), g, Candidate{1, 70})
	staged(t, g, 1, 1)
	// Both partial batches fit. The older card wins even though it is listed last.
	c := submit(context.Background(), g, Candidate{1, 30}, Candidate{0, 40})
	for _, ch := range []<-chan result{a, c} {
		if l := get(t, ch, nil); l.Card != 0 || l.Size != 2 || l.Tokens != 100 || l.Reason != "tokens" {
			t.Fatal(l)
		}
	}
	d := submit(context.Background(), g, Candidate{1, 31})
	if l := get(t, b, nil); l.Reason != "before-cap" || l.Tokens != 70 || l.Size != 1 {
		t.Fatal(l)
	}
	staged(t, g, 1, 1)
	if err := g.Reload(Config{Batch: 7}); err != ErrConfig {
		t.Fatal(err)
	}
	staged(t, g, 1, 1)
	if err := g.Reload(Config{}); err != nil {
		t.Fatal(err)
	}
	if l := get(t, d, nil); l.Tokens != 31 || l.Reason != "reload" {
		t.Fatal(l)
	}
}
func TestCapacityAndLowLoad(t *testing.T) {
	g := gate(t, policy)
	for i := 0; i < 4; i++ {
		must(t, g, 0, 0)
	}
	if l := must(t, g, 0, 20); l.Reason != "capacity" {
		t.Fatal(l)
	}
	held := must(t, g, 1, 0)
	ch := submit(context.Background(), g, Candidate{1, 20})
	staged(t, g, 1, 1)
	held.Release()
	held.Release()
	if l := get(t, ch, nil); l.Reason != "low" {
		t.Fatal(l)
	}
}
func TestCancelAndRearm(t *testing.T) {
	cfg := policy
	cfg.MaxWaitMS = 150
	g := gate(t, cfg)
	must(t, g, 0, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	ch := submit(ctx, g, Candidate{0, 40})
	staged(t, g, 0, 1)
	other := submit(context.Background(), g, Candidate{0, 35})
	staged(t, g, 0, 2)
	cancel()
	get(t, ch, context.Canceled)
	l := get(t, other, nil)
	if l.Size != 1 || l.Tokens != 35 || l.Reason != "timeout" || l.Wait < 150*time.Millisecond {
		t.Fatal(l)
	}
	if _, err := g.Acquire(ctx, nil); err != context.Canceled {
		t.Fatal(err)
	}
}
func TestWithdrawAndCancelLast(t *testing.T) {
	g := gate(t, policy)
	must(t, g, 0, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	ch := submit(ctx, g, Candidate{0, 80})
	staged(t, g, 0, 1)
	cancel()
	get(t, ch, context.Canceled)
	ch = submit(context.Background(), g, Candidate{0, 20})
	staged(t, g, 0, 1)
	if err := g.SetReady(0, false); err != nil {
		t.Fatal(err)
	}
	if _, err := g.Acquire(context.Background(), []Candidate{{0, 0}}); err != ErrCapacity {
		t.Fatal(err)
	}
	if err := g.SetReady(0, true); err != nil {
		t.Fatal(err)
	}
	get(t, ch, ErrUnavailable)
	if err := g.SetReady(100, true); err != ErrUnavailable {
		t.Fatal(err)
	}
}
func TestColdBypassWhilePartial(t *testing.T) {
	g := gate(t, policy)
	must(t, g, 0, 0)
	ch := submit(context.Background(), g, Candidate{0, 40})
	staged(t, g, 0, 1)
	// Don't redirect a low-load request to fill a hot card.
	l, err := g.Acquire(context.Background(), []Candidate{{0, 20}, {1, 20}})
	if err != nil {
		t.Fatal(err)
	}
	defer l.Release()
	if l.Card != 1 || l.ID != 0 || l.Wait != 0 {
		t.Fatal(l)
	}
	if l := must(t, g, 0, 0); l.Wait != 0 {
		t.Fatal(l)
	}
	staged(t, g, 0, 1)
	if err := g.Reload(Config{}); err != nil {
		t.Fatal(err)
	}
	get(t, ch, nil)
}
func TestConcurrentReconfiguration(t *testing.T) {
	cfg := policy
	cfg.MaxWaitMS = 3
	g := gate(t, cfg)
	var wg sync.WaitGroup
	for j := 0; j < 16; j++ {
		wg.Add(1)
		go func(j int) {
			defer wg.Done()
			for k := 0; k < 75; k++ {
				if j == 0 {
					g.SetReady(0, k%3 != 0)
					continue
				}
				if j == 1 {
					if k%2 == 0 {
						g.Reload(Config{})
					} else {
						g.Reload(cfg)
					}
					continue
				}
				ctx, cancel := context.WithTimeout(context.Background(), time.Millisecond)
				l, err := g.Acquire(ctx, []Candidate{{0, 40}, {1, 45}})
				cancel()
				switch err {
				case nil:
					if l.Size > 3 || l.Tokens > 100 {
						t.Error("bound exceeded")
					}
					l.Release()
				case ErrCapacity, ErrUnavailable, context.DeadlineExceeded:
				default:
					t.Error(err)
				}
			}
		}(j)
	}
	wg.Wait()
}

func ExampleGate_Acquire() {
	g, _ := New(2, 42, Config{Batch: 6, MinInFlight: 12, MaxUncached: 7500, MaxWaitMS: 1600})
	l, err := g.Acquire(context.Background(), []Candidate{{Card: 0, Uncached: 1100}, {Card: 1, Uncached: 0}})
	if err != nil {
		return
	}
	defer l.Release() // In a proxy, hold this through response streaming.
	fmt.Println(l.Card, l.Reason, l.Wait)
	// Output: 0 bypass 0s
}

func TestCancelSecondMember(t *testing.T) {
	g := gate(t, policy)
	must(t, g, 0, 0)
	first := submit(context.Background(), g, Candidate{0, 45})
	staged(t, g, 0, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	second := submit(ctx, g, Candidate{0, 20})
	staged(t, g, 0, 2)
	cancel()
	get(t, second, context.Canceled)
	third := must(t, g, 0, 55)
	if l := get(t, first, nil); l.ID != third.ID || l.Tokens != 100 || l.Size != 2 {
		t.Fatal(l)
	}
}

func TestCancelAfterFlush(t *testing.T) {
	g := gate(t, policy)
	must(t, g, 0, 0)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	ch := submit(ctx, g, Candidate{0, 20})
	staged(t, g, 0, 1)
	// Force both events before the waiter can reacquire the gate.
	g.mu.Lock()
	flush(&g.cards[0], "reload")
	cancel()
	g.mu.Unlock()
	get(t, ch, context.Canceled)
}
