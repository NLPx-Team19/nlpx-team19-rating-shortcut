// Serves the rating demo: a static page that runs both models in the visitor's browser.
// It never receives a review. The two model files are data in a folder, checked at start.
package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net/http"
	"os"
	"path"
	"strings"
	"sync/atomic"
	"time"
)

//go:embed ui
var uiFiles embed.FS

//go:embed models.sha256
var modelList string

const (
	pagePolicy = "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; font-src 'self'; connect-src 'self'; worker-src 'self'; " +
		"base-uri 'none'; form-action 'none'; frame-ancestors 'none'; require-trusted-types-for 'script'; trusted-types page"
	workerPolicy = "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'; worker-src 'self'"
	maxDownloads = 32
)

var kinds = map[string]string{
	".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
	".woff2": "font/woff2",
	".mjs":   "text/javascript; charset=utf-8", ".json": "application/json", ".wasm": "application/wasm", ".txt": "text/plain; charset=utf-8",
}

type page struct {
	kind, tag string
	body      []byte
}

type server struct {
	hosts     map[string]bool
	pages     map[string]page
	models    atomic.Pointer[map[string]*os.File] // opened and checked once; a file swapped later is not served
	downloads chan struct{}
}

func newServer(hosts []string) (*server, error) {
	s := &server{hosts: map[string]bool{}, pages: map[string]page{}, downloads: make(chan struct{}, maxDownloads)}
	for _, h := range hosts {
		s.hosts[h] = true
	}
	err := fs.WalkDir(uiFiles, "ui", func(name string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		kind := kinds[path.Ext(name)]
		if kind == "" {
			return fmt.Errorf("%s: unknown kind of file", name)
		}
		body, err := uiFiles.ReadFile(name)
		sum := sha256.Sum256(body)
		s.pages[strings.TrimPrefix(name, "ui")] = page{kind, `"` + hex.EncodeToString(sum[:12]) + `"`, body}
		return err
	})
	if err != nil {
		return nil, err
	}
	s.pages["/"] = s.pages["/index.html"]
	delete(s.pages, "/index.html")
	return s, nil
}

// loadModels opens the two files if they are exactly the expected ones.
func (s *server) loadModels(folder string) error {
	models := map[string]*os.File{}
	lines := bufio.NewScanner(strings.NewReader(modelList))
	for lines.Scan() {
		want, name, ok := strings.Cut(lines.Text(), "  ")
		if !ok || len(want) != 64 {
			return fmt.Errorf("bad line in models.sha256")
		}
		f, err := os.Open(path.Join(folder, name))
		if err != nil {
			return err
		}
		h := sha256.New()
		if _, err := io.Copy(h, f); err != nil {
			f.Close()
			return err
		}
		if hex.EncodeToString(h.Sum(nil)) != want {
			f.Close()
			return fmt.Errorf("%s is not the expected file", name)
		}
		// ".bin": Cloudflare keeps copies of these by default. The hash makes every version a new address.
		models["/models/"+strings.TrimSuffix(name, ".onnx")+"-"+want[:16]+".bin"] = f
	}
	s.models.Store(&models)
	return lines.Err()
}

func (s *server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h := w.Header()
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("Referrer-Policy", "no-referrer")
	h.Set("Cross-Origin-Opener-Policy", "same-origin")
	h.Set("Cross-Origin-Embedder-Policy", "require-corp")
	h.Set("Cross-Origin-Resource-Policy", "same-origin")
	h.Set("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=(), usb=()")
	h.Set("Strict-Transport-Security", "max-age=31536000")
	h.Set("Content-Security-Policy", pagePolicy)
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		h.Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if r.URL.Path == "/healthz" {
		io.WriteString(w, "ok\n")
		return
	}
	if !s.hosts[r.Host] {
		http.Error(w, "unknown host", http.StatusMisdirectedRequest)
		return
	}
	if strings.HasPrefix(r.URL.Path, "/models/") {
		models := s.models.Load()
		if models == nil {
			h.Set("Retry-After", "10")
			h.Set("Cache-Control", "no-store")
			http.Error(w, "the models are not ready yet", http.StatusServiceUnavailable)
			return
		}
		f := (*models)[r.URL.Path]
		if f == nil {
			h.Set("Cache-Control", "no-store")
			http.NotFound(w, r)
			return
		}
		select {
		case s.downloads <- struct{}{}:
			defer func() { <-s.downloads }()
		default:
			h.Set("Retry-After", "30")
			h.Set("Cache-Control", "no-store")
			http.Error(w, "too many downloads right now", http.StatusServiceUnavailable)
			return
		}
		info, err := f.Stat()
		if err != nil {
			http.Error(w, "not available", http.StatusInternalServerError)
			return
		}
		http.NewResponseController(w).SetWriteDeadline(time.Now().Add(30 * time.Minute))
		h.Set("Content-Type", "application/octet-stream")
		h.Set("Cache-Control", "public, max-age=31536000, immutable")
		http.ServeContent(w, r, "", time.Time{}, io.NewSectionReader(f, 0, info.Size()))
		return
	}
	p, ok := s.pages[r.URL.Path]
	if !ok {
		http.NotFound(w, r)
		return
	}
	if r.URL.Path == "/worker.js" || strings.HasPrefix(r.URL.Path, "/ort/") {
		h.Set("Content-Security-Policy", workerPolicy)
	}
	h.Set("Content-Type", p.kind)
	h.Set("Cache-Control", "no-cache")
	h.Set("ETag", p.tag)
	http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(p.body))
}

func main() {
	listen := flag.String("listen", "127.0.0.1:8080", "address")
	hosts := flag.String("hosts", "127.0.0.1:8080", "accepted Host names, separated by commas")
	models := flag.String("models", "/models", "folder with A.onnx and B.onnx")
	flag.Parse()
	s, err := newServer(strings.Split(*hosts, ","))
	if err != nil {
		log.Fatal(err)
	}
	go func() { // a new deployment starts with an empty folder
		for err := s.loadModels(*models); err != nil; err = s.loadModels(*models) {
			log.Printf("models: %v; trying again", err)
			time.Sleep(10 * time.Second)
		}
		log.Print("models ready")
	}()
	log.Fatal((&http.Server{
		Addr: *listen, Handler: s, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 10 * time.Second,
		WriteTimeout: 2 * time.Minute, IdleTimeout: time.Minute, MaxHeaderBytes: 16 << 10, ErrorLog: log.New(io.Discard, "", 0),
	}).ListenAndServe())
}
