package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"
)

// worker talks to worker.py: a 4-byte length and UTF-8 text in, two 8-byte
// floating point numbers out.
type worker struct {
	cmd *exec.Cmd
	in  io.WriteCloser
	out *os.File
}

func startWorker(python, script, models, threads string) (model, error) {
	for _, name := range []string{"roberta_A", "roberta_B"} {
		if _, err := os.Stat(filepath.Join(models, name)); errors.Is(err, os.ErrNotExist) {
			return nil, errEmpty
		}
	}
	// -I ignores the environment and the working directory.
	cmd := exec.Command(python, "-I", "-B", script, models, threads)
	cmd.Env = []string{"PATH=/usr/bin:/bin", "HOME=/nonexistent", "HF_HUB_OFFLINE=1", "TOKENIZERS_PARALLELISM=false"}
	cmd.Dir = "/"
	cmd.Stderr = os.Stderr
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	out, childOut, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	cmd.Stdout = childOut
	err = cmd.Start()
	childOut.Close()
	if err != nil {
		out.Close()
		return nil, err
	}
	w := &worker{cmd, in, out}
	if _, err := w.ask("A wonderful film.", 2*time.Minute); err != nil {
		w.close()
		return nil, fmt.Errorf("starting: %w", err)
	}
	return w, nil
}

func (w *worker) ask(text string, limit time.Duration) (answer, error) {
	// The deadline also ends a blocked write: killing the process closes the pipe.
	kill := time.AfterFunc(limit, func() { _ = w.cmd.Process.Kill() })
	defer kill.Stop()
	message := binary.BigEndian.AppendUint32(nil, uint32(len(text)))
	if _, err := w.in.Write(append(message, text...)); err != nil {
		return answer{}, fmt.Errorf("model process stopped reading: %w", err)
	}
	var raw [16]byte
	if _, err := io.ReadFull(w.out, raw[:]); err != nil {
		return answer{}, fmt.Errorf("no answer within %v or process ended: %w", limit, err)
	}
	a := answer{math.Float64frombits(binary.BigEndian.Uint64(raw[:8])), math.Float64frombits(binary.BigEndian.Uint64(raw[8:]))}
	for _, p := range []float64{a.A, a.B} {
		if !(p >= 0 && p <= 1) { // also catches NaN
			return answer{}, fmt.Errorf("model process answered with a number that is no probability")
		}
	}
	return a, nil
}

func (w *worker) close() {
	_ = w.cmd.Process.Kill()
	_ = w.cmd.Wait()
	w.out.Close()
}
