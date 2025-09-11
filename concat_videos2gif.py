import cv2
import numpy as np
import imageio.v3 as iio
import os


WIDTH   = 1920
HEIGHT  = 1080


def frame_at_time(cap, t_sec, last_valid):
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t_sec*1000.0, 0))
    ok, frame = cap.read()
    if ok and frame is not None:
        return frame, frame
    return last_valid, last_valid


video_1_path    = "./demo_data/original_video.mp4"
video_1         = cv2.VideoCapture(video_1_path)
video_2_path    = "./demo_data/output.mp4"
video_2         = cv2.VideoCapture(video_2_path)
if not video_1.isOpened() or not video_2.isOpened(): 
    raise RuntimeError("Failed to open one or both inputs.")

fps_1           = video_1.get(cv2.CAP_PROP_FPS)
frame_count_1   = int(video_1.get(cv2.CAP_PROP_FRAME_COUNT))
duration_1      = frame_count_1 / fps_1
fps_2           = video_2.get(cv2.CAP_PROP_FPS)
frame_count_2   = int(video_2.get(cv2.CAP_PROP_FRAME_COUNT))
duration_2      = frame_count_2 / fps_2

fps             = min(fps_1, fps_2)
dt              = 1.0 / fps
duration        = min(duration_1, duration_2)

fourcc          = cv2.VideoWriter_fourcc(*"mp4v")
output_mp4_path = "./demo_data/result.mp4"
vw              = cv2.VideoWriter(output_mp4_path, fourcc, fps, (WIDTH // 3, HEIGHT // 6))
if not vw.isOpened():
    raise RuntimeError("Failed to create VideoWriter.")

gif_frames      = []
idx             = 0
t               = 0.0
last_1, last_2  = None, None
while t <= duration + 1e-6: 
    f1, last_1  = frame_at_time(video_1, t, last_1)
    f2, last_2  = frame_at_time(video_2, t, last_2)
    if f1 is None or f2 is None:
        break

    f1          = cv2.resize(f1, (WIDTH // 6, HEIGHT // 6), interpolation=cv2.INTER_AREA)
    f2          = cv2.resize(f2, (WIDTH // 6, HEIGHT // 6), interpolation=cv2.INTER_AREA)

    f           = np.hstack([f1, f2])
    vw.write(f)
    f_rgb       = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    gif_frames.append(f_rgb)

    idx += 1
    t   += dt

vw.release()
video_1.release()
video_2.release()
output_gif_path = "./demo_data/result.gif"
iio.imwrite(output_gif_path, gif_frames, plugin="pillow")