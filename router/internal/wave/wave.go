// Package wave groups warm requests for the same replica before dispatch.
// Each successful Acquire owns one slot until its caller releases the lease.
// Callers supply eligible cards and trusted per-card cache estimates.
package wave

import (
	"context"
	"errors"
	"sync"
	"time"
)

var (
	ErrConfig      = errors.New("wave: invalid gate configuration")
	ErrCapacity    = errors.New("wave: no eligible slot")
	ErrUnavailable = errors.New("wave: replica withdrawn")
)

// Config controls one policy across independent cards. Batch zero disables waiting.
// Otherwise require at least two members, a positive token budget, a wait of
// 1..60000 ms and space for MinInFlight active slots plus a full batch.
type Config struct {
	Batch, MaxUncached, MaxWaitMS, MinInFlight int
}

func (c Config) valid(slots int) bool {
	return c.Batch == 0 || (c.Batch >= 2 && c.Batch <= slots &&
		c.MaxUncached > 0 && c.MaxWaitMS > 0 && c.MaxWaitMS <= 60000 &&
		c.MinInFlight > 0 && c.MinInFlight <= slots-c.Batch)
}

// Candidate is one eligible destination. A nonpositive Uncached estimate
// means bypass (cold prefix, unverified hit, or latency-sensitive request).
type Candidate struct {
	Card, Uncached int
}

// Lease describes a dispatch. Bypassed requests have size one and ID zero.
// A batch ID identifies a release by this gate, not an engine iteration.
type Lease struct {
	Card, Size, Tokens int
	ID                 uint64
	Reason             string
	Wait               time.Duration
	release            func()
}

// Release returns this slot exactly once, even if the lease is copied.
func (l Lease) Release() { l.release() }

type card struct {
	busy    int // Includes staged requests, which already own a slot.
	down    bool
	epoch   uint64
	pending *batch
}

type entry struct {
	start time.Time
	miss  int
}

type batch struct {
	id      uint64
	total   int
	entries []*entry
	timer   *time.Timer
	done    chan struct{}
	reason  string
}

// Gate serializes placement and reservation. No lock is held during a wait.
type Gate struct {
	mu    sync.Mutex
	cfg   Config
	slots int
	cards []card
	next  uint64
}

// New creates a gate with all cards available and a fixed slot limit per card.
func New(cards, slots int, cfg Config) (*Gate, error) {
	if cards < 1 || slots < 1 || !cfg.valid(slots) {
		return nil, ErrConfig
	}
	return &Gate{cards: make([]card, cards), slots: slots, cfg: cfg}, nil
}

// Reload flushes pending requests before changing the policy. Invalid settings
// leave the old policy and timers intact.
func (g *Gate) Reload(cfg Config) error {
	if !cfg.valid(g.slots) {
		return ErrConfig
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if cfg != g.cfg {
		for i := range g.cards {
			flush(&g.cards[i], "reload")
		}
		g.cfg = cfg
	}
	return nil
}

// SetReady withdraws a card without interrupting dispatched work. Waiters
// from an old generation cannot dispatch after a rapid recovery.
func (g *Gate) SetReady(i int, ready bool) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if i < 0 || i >= len(g.cards) {
		return ErrUnavailable
	}
	c := &g.cards[i]
	withdrawn := !ready
	if c.down != withdrawn {
		c.down = withdrawn
		c.epoch++
		if !ready {
			flush(c, "withdrawn")
		}
	}
	return nil
}

func (c *card) active() int {
	if c.pending == nil {
		return c.busy
	}
	return c.busy - len(c.pending.entries)
}

func (g *Gate) eligible(c *card, miss int) bool {
	return g.cfg.Batch != 0 && miss > 0 && miss <= g.cfg.MaxUncached && c.active() >= g.cfg.MinInFlight
}

// Choose the least occupied card, breaking ties by caller order. Only if
// that choice could wait, prefer the oldest partially filled batch that fits.
func (g *Gate) choose(options []Candidate) (Candidate, bool) {
	best, partial := Candidate{Card: -1}, Candidate{Card: -1}
	for _, x := range options {
		if x.Card < 0 || x.Card >= len(g.cards) {
			continue
		}
		c := &g.cards[x.Card]
		if c.down || c.busy >= g.slots {
			continue
		}
		if best.Card < 0 || c.busy < g.cards[best.Card].busy {
			best = x
		}
		b := c.pending
		if b != nil && g.eligible(c, x.Uncached) && x.Uncached <= g.cfg.MaxUncached-b.total &&
			(partial.Card < 0 || b.id < g.cards[partial.Card].pending.id) {
			partial = x
		}
	}
	if best.Card < 0 {
		return best, false
	}
	if partial.Card >= 0 && g.eligible(&g.cards[best.Card], best.Uncached) {
		best = partial
	}
	return best, true
}

func flush(c *card, reason string) {
	if b := c.pending; b != nil {
		c.pending = nil
		b.timer.Stop()
		b.reason = reason
		close(b.done)
	}
}

func (g *Gate) arm(c *card, b *batch) {
	first := b.entries[0]
	deadline := first.start.Add(time.Duration(g.cfg.MaxWaitMS) * time.Millisecond)
	b.timer = time.AfterFunc(time.Until(deadline), func() {
		g.mu.Lock()
		defer g.mu.Unlock()
		// A stopped timer may already be waiting for the lock.
		if c.pending == b && b.entries[0] == first {
			flush(c, "timeout")
		}
	})
}

func (g *Gate) stage(c *card, e *entry) *batch {
	if c.pending != nil && e.miss > g.cfg.MaxUncached-c.pending.total {
		flush(c, "before-cap")
	}
	if c.pending == nil {
		g.next++
		c.pending = &batch{id: g.next, done: make(chan struct{})}
	}
	b := c.pending
	b.total += e.miss
	b.entries = append(b.entries, e)
	if len(b.entries) == 1 {
		g.arm(c, b)
	}
	switch {
	case len(b.entries) == g.cfg.Batch:
		flush(c, "count")
	case b.total == g.cfg.MaxUncached:
		flush(c, "tokens")
	case c.busy == g.slots:
		flush(c, "capacity")
	}
	return b
}

func (g *Gate) cancel(c *card, b *batch, e *entry) {
	if c.pending != b {
		return
	}
	for i, x := range b.entries {
		if x != e {
			continue
		}
		b.total -= e.miss
		b.entries = append(b.entries[:i], b.entries[i+1:]...)
		if i == 0 {
			b.timer.Stop()
			if len(b.entries) == 0 {
				c.pending = nil
			} else {
				g.arm(c, b)
			}
		}
		break
	}
}

func (g *Gate) release(c *card) {
	c.busy--
	if c.active() < g.cfg.MinInFlight {
		flush(c, "low")
	}
}

// Acquire reserves a slot and waits for dispatch or cancellation. Provide
// each card at most once, after filtering for hard routing constraints.
// On success, defer lease.Release() until the upstream response is closed.
func (g *Gate) Acquire(ctx context.Context, options []Candidate) (Lease, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return Lease{}, err
	}
	x, ok := g.choose(options)
	if !ok {
		return Lease{}, ErrCapacity
	}
	c := &g.cards[x.Card]
	wait := g.eligible(c, x.Uncached)
	c.busy++
	l := Lease{Card: x.Card, Size: 1, Reason: "bypass"}
	if wait {
		epoch := c.epoch
		e := &entry{start: time.Now(), miss: x.Uncached}
		b := g.stage(c, e)
		g.mu.Unlock()
		select {
		case <-ctx.Done():
		case <-b.done:
		}
		g.mu.Lock()
		if err := ctx.Err(); err != nil {
			g.cancel(c, b, e)
			g.release(c)
			return Lease{}, err
		}
		if c.epoch != epoch {
			g.release(c)
			return Lease{}, ErrUnavailable
		}
		l.ID, l.Size, l.Tokens, l.Reason, l.Wait = b.id, len(b.entries), b.total, b.reason, time.Since(e.start)
	}
	l.release = sync.OnceFunc(func() {
		g.mu.Lock()
		defer g.mu.Unlock()
		g.release(c)
	})
	return l, nil
}
