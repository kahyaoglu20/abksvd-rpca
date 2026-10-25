# Architecture

## Principles

1. **Constant cost per frame.** Nothing in the per-frame path depends on how
   long the system has been running. Batch work (PCP) happens on a short
   window, at bootstrap and on a slow schedule.
2. **Statistics first, networks where they pay.** The math front end runs on
   every frame and on every sensor; neural networks are an optional, budgeted
   resource that the scheduler spends on specific questions.
3. **Thresholds in units of measured noise.** Never in raw sensor units. This
   is what makes one pipeline serve a webcam, a 14-bit thermal core, a radar
   and a lidar.
4. **Board knowledge is data.** Thread counts, accelerators, thermal limits
   and service levels live in TOML profiles, not in code.
5. **Extension without modification.** Sources, modalities and models are
   plugins discovered by name; nothing downstream knows which sensor or
   network is in use.
6. **The engine is deterministic and owns no threads.** Real time, I/O and
   concurrency live in the runner and the executors, at the edges.

## Data flow

```
Frame ──▶ Modality.signal() ──▶ BackgroundModel.step() ──▶ MotionDetector.detect()
  (raw)     (2-D float32)          │ work grid, stabilise,      │ z-map / CFAR, blobs,
                                   │ project, learn, noise map   │ significance scores
                                   ▼                             ▼
                              BackgroundStep             BackgroundModel.screen()
                                                         (ghost / light / scene change)
                                                                 │ motion detections
              AttentionScheduler.plan() ──▶ Executor.submit() ───┤
              (verify, refresh, sweep;       (sync or async)     │ model detections,
               token-bucket budget)                              │ verdicts on tracks
                                                                 ▼
                                                 fuse() ──▶ Tracker.update()
                                                                 │
                         ┌───────────────────────────────────────┤
                         ▼                                       ▼
          protect boxes → next BackgroundModel.step     FrameResult ──▶ Runner ──▶ console / JSONL
          movers → noise map exclusion                       │
                                                             ▼
                                     Governor.observe(frame time, temperature) → next level
```

## Feedback loops

The system is not a pipe; three loops make it robust.

| Loop | From → to | Purpose |
|---|---|---|
| Protection | confirmed tracks → background update | A stopped target is not learned into the background (no ghosting at traffic lights). Only tracks that *earned* it are protected — seen to travel, or confirmed by a model — and unverified stationary tracks lose protection after `protect_still_s`, so a mistaken track cannot make an error permanent. |
| Verification | model verdicts → tracker | A model look that finds nothing twice rejects a track as clutter (swaying branches, glints); a positive look labels it and refines its box. |
| Service level | frame time, temperature → every stage | The governor trades resolution, update cadence, model use and frame rate for headroom, with hysteresis. |

## Contracts

| Contract | Defined in | Implemented by |
|---|---|---|
| `Source._read() → (data, timestamp, meta)` | `sensors/base.py` | synthetic camera/radar/lidar, `video`, `images`, `npy`, plugins |
| `Modality.signal / display / ai_image`, `detect_defaults`, `noise_floor` | `sensors/base.py` | `camera`, `thermal`, `radar`, `lidar`, plugins |
| `VisionModel.infer(crops) → detections per crop` + `ModelCard` | `perception/model.py` | `onnx`, `simulated`, plugins |
| `DeviceProfile` (TOML) | `platform/profile.py` | `platform/profiles/*.toml`, user files |
| `FrameResult`, `TrackView`, `Detection` | `types.py` | the engine; consumed by the runner, console, recorder |

## Threads

| Thread | Owns | Talks to others through |
|---|---|---|
| runner | source, pipeline, tracker, background | publishes immutable `FrameResult`s; drains a command queue *between* frames |
| model worker (async mode only) | the vision model | a queue of one job in, a list of results out |
| console (one per request) | nothing | reads the latest published result; enqueues commands |

Because commands are applied between frames by the runner thread itself,
the pipeline needs no locks.

## Failure handling

| Situation | Behaviour |
|---|---|
| Model raises | Error event, the frame continues without it. |
| Model too slow for the budget | Tokens accumulate; it runs every few frames at the granted average share. |
| Background wrong (ghost, light, scene change) | Screened out of detections and healed immediately; large changes trigger re-learning. |
| Board overheats or falls behind | Governor steps down the service ladder; steps back up after sustained headroom. |
| Source ends or fails | Runner stops; the console shows *Ended* or *Error* with the message; the CLI exits non-zero on error. |
| Missing optional library | Pure-NumPy fallbacks (labelling, assignment); plugins report what is missing in `abksvd plugins`. |
