// Command ratingdemo serves the "does a rating change the answer?" demo.
//
// It is the only part that touches the network. The models run in a child
// process (worker.py) that gets one checked text at a time over a pipe and can
// answer with exactly two numbers, so nothing a visitor types can come back as
// anything else than two probabilities. No text is logged or stored.
package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

func main() {
	listen := flag.String("listen", "127.0.0.1:8019", "address to serve")
	models := flag.String("models", "/models", "read-only folder with the models A and B")
	worker := flag.String("worker", "/app/worker.py", "model process")
	python := flag.String("python", "/usr/local/bin/python3", "Python interpreter")
	threads := flag.String("threads", "2", "CPU threads for the models")
	hosts := flag.String("hosts", "127.0.0.1:8019,localhost:8019", "comma-separated Host values to answer")
	trust := flag.String("trust-proxy", "", "IP address of the proxy whose Cf-Connecting-Ip names the visitor")
	flag.Parse()
	log.SetFlags(0)

	if *trust != "" && net.ParseIP(*trust) == nil {
		log.Fatalf("-trust-proxy: %q is not an IP address", *trust)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	engine := newEngine(func() (model, error) { return startWorker(*python, *worker, *models, *threads) })
	go engine.run(ctx)
	s, err := newServer(engine, strings.Split(*hosts, ","), *trust)
	if err != nil {
		log.Fatal(err)
	}
	go engine.warm(ctx, s.exampleTexts())

	l, err := net.Listen("tcp", *listen)
	if err != nil {
		log.Fatal(err)
	}
	hs := &http.Server{
		Handler:           s,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      40 * time.Second,
		IdleTimeout:       30 * time.Second,
		MaxHeaderBytes:    16 << 10,
		ErrorLog:          log.New(discard{}, "", 0), // its messages quote visitors' input and addresses
	}
	go func() {
		<-ctx.Done()
		c, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = hs.Shutdown(c)
	}()
	log.Printf("listening on %s; loading the models", *listen)
	if err := hs.Serve(limitConns(l, 128)); !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(err)
	}
	engine.wait()
}

type discard struct{}

func (discard) Write(p []byte) (int, error) { return len(p), nil }

// limitConns stops accepting while n connections are open.
func limitConns(l net.Listener, n int) net.Listener {
	return &limited{l, make(chan struct{}, n)}
}

type limited struct {
	net.Listener
	slots chan struct{}
}

func (l *limited) Accept() (net.Conn, error) {
	l.slots <- struct{}{}
	c, err := l.Listener.Accept()
	if err != nil {
		<-l.slots
		return nil, err
	}
	return &limitedConn{Conn: c, done: func() { <-l.slots }}, nil
}
