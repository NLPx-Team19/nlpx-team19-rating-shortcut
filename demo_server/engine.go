package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"log"
	"sync"
	"sync/atomic"
	"time"
)

// answer holds how positive each model finds a text, 0 to 1.
type answer struct {
	A float64 `json:"A"`
	B float64 `json:"B"`
}

type model interface {
	ask(text string, limit time.Duration) (answer, error)
	close()
}

var (
	errBusy    = errors.New("busy")
	errLoading = errors.New("loading")
	errFailed  = errors.New("failed")
	errEmpty   = errors.New("no models in the folder yet")
)

const (
	queueLength = 16 // at most this many visitors wait; more are told to retry
	cacheSize   = 4096
)

type job struct {
	ctx   context.Context
	text  string
	reply chan result
}

type result struct {
	answer answer
	err    error
}

// engine runs one text at a time, visitors before warm-up.
type engine struct {
	start   func() (model, error)
	askTime time.Duration
	visitor chan job
	idle    chan job
	ready   atomic.Bool
	empty   atomic.Bool // the models were not copied in yet
	stopped chan struct{}

	mu    sync.Mutex
	cache map[[32]byte]answer
	order [][32]byte // oldest first
}

func newEngine(start func() (model, error)) *engine {
	return &engine{start: start, askTime: 15 * time.Second, visitor: make(chan job, queueLength), idle: make(chan job),
		stopped: make(chan struct{}), cache: map[[32]byte]answer{}}
}

func (e *engine) wait() { <-e.stopped }

// run keeps one model process alive. A process that fails or hangs on a text is
// replaced; that visitor gets an error, everybody else just waits a little.
func (e *engine) run(ctx context.Context) {
	defer close(e.stopped)
	pause := time.Second
	for ctx.Err() == nil {
		m, err := e.start()
		e.empty.Store(errors.Is(err, errEmpty))
		if e.empty.Load() {
			pause = 5 * time.Second
		}
		if err != nil {
			log.Printf("models: %v; trying again in %v", err, pause)
			select {
			case <-ctx.Done():
			case <-time.After(pause):
			}
			pause = min(2*pause, time.Minute)
			continue
		}
		pause = time.Second
		e.ready.Store(true)
		log.Print("models ready")
		err = e.serve(ctx, m)
		e.ready.Store(false)
		m.close()
		if err != nil {
			log.Printf("models: %v; restarting", err) // never contains the text
		}
	}
}

func (e *engine) serve(ctx context.Context, m model) error {
	for {
		var j job
		select {
		case j = <-e.visitor:
		default:
			select {
			case <-ctx.Done():
				return nil
			case j = <-e.visitor:
			case j = <-e.idle:
			}
		}
		if j.ctx.Err() != nil {
			continue // the visitor left while waiting
		}
		a, err := m.ask(j.text, e.askTime)
		if err != nil {
			j.reply <- result{err: errFailed}
			return err
		}
		e.remember(j.text, a)
		j.reply <- result{answer: a}
	}
}

func (e *engine) known(text string) (answer, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	a, ok := e.cache[sha256.Sum256([]byte(text))]
	return a, ok
}

func (e *engine) remember(text string, a answer) {
	key := sha256.Sum256([]byte(text)) // the text itself is not kept
	e.mu.Lock()
	defer e.mu.Unlock()
	if _, ok := e.cache[key]; ok {
		return
	}
	if len(e.order) >= cacheSize {
		delete(e.cache, e.order[0])
		e.order = e.order[1:]
	}
	e.cache[key] = a
	e.order = append(e.order, key)
}

func (e *engine) ask(ctx context.Context, text string) (answer, error) {
	if a, ok := e.known(text); ok {
		return a, nil
	}
	if !e.ready.Load() {
		return answer{}, errLoading
	}
	j := job{ctx, text, make(chan result, 1)}
	select {
	case e.visitor <- j:
	default:
		return answer{}, errBusy
	}
	select {
	case r := <-j.reply:
		return r.answer, r.err
	case <-ctx.Done():
		return answer{}, errBusy
	}
}

// warm answers the examples while nobody is waiting, so that they are instant.
func (e *engine) warm(ctx context.Context, texts []string) {
	for _, t := range texts {
		j := job{ctx, t, make(chan result, 1)}
		select {
		case <-ctx.Done():
			return
		case e.idle <- j:
		}
		select {
		case <-ctx.Done():
			return
		case <-j.reply:
		}
	}
	log.Printf("%d example answers ready", len(texts))
}
