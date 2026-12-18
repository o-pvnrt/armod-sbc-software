"""Expressive 60 FPS Pygame eye renderer with smoothing, blinking, and idle glances.

Zero OpenCV dependency — designed for the ``armod_face`` ROS 2 node subscribed
to normalized face coordinates from ``/vision/face_position``.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pygame


@dataclass(frozen=True)
class GazeObservation:
    """Immutable gaze observation snapshot consumed by EyeRenderer."""

    detected: bool = False
    tx: float = 0.0  # Normalized horizontal target in [-1.0, 1.0] (-1=left, +1=right)
    ty: float = 0.0  # Normalized vertical target in [-1.0, 1.0] (-1=top, +1=bottom)
    face_size: float = 0.0  # Relative face width (0.0 to 1.0) from PointStamped.point.z
    last_seen_time: float = 0.0  # time.monotonic() of most recent detection
    face_topic_fps: float = 0.0  # Incoming /vision/face_position rate (Hz)
    flip_x: bool = True
    flip_y: bool = False
    debug_frame_rgb: Optional[np.ndarray] = None


@dataclass
class RendererConfig:
    """Visual and animation tuning parameters for EyeRenderer."""

    fullscreen: bool = True
    window_size: tuple[int, int] = (1280, 720)
    window_title: str = "ARMoD Face"
    target_fps: int = 60
    debug: bool = False

    # Colors
    bg_color: tuple[int, int, int] = (10, 13, 20)
    sclera_color: tuple[int, int, int] = (242, 246, 252)
    closed_lid_color: tuple[int, int, int] = (140, 150, 168)
    pupil_outer_color: tuple[int, int, int] = (24, 30, 44)
    pupil_inner_color: tuple[int, int, int] = (12, 15, 22)

    # Smoothing & behavior
    track_smoothing_tau: float = 0.085  # Lower = faster response (seconds)
    idle_smoothing_tau: float = 0.24
    idle_timeout_sec: float = 2.0
    blink_interval_min: float = 3.0
    blink_interval_max: float = 6.0

    # 3D gaze geometry & eye-contact tuning
    camera_hfov_deg: float = 66.0  # Pi Camera 3 standard (~66 deg; Wide ~102 deg)
    camera_aspect: float = 16.0 / 9.0
    face_width_m: float = 0.145  # Average human face bbox width (meters)
    eye_separation_m: float = 0.068  # Physical distance between rendered eyes (~7" display)
    gaze_gain: float = 1.0  # Multiplier on 3D projected pupil deflection
    vergence_scale: float = 1.2  # 1.0 = physical vergence; >1.0 = slightly stronger lock-in
    sclera_shift_gain: float = 0.03  # Subtle whole-eye parallax (fraction of screen size)
    gaze_offset_x: float = 0.0  # Optional center calibration bias in normalized coords
    gaze_offset_y: float = 0.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_color(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = _clamp(t, 0.0, 1.0)
    return (
        int(round(_lerp(c1[0], c2[0], t))),
        int(round(_lerp(c1[1], c2[1], t))),
        int(round(_lerp(c1[2], c2[2], t))),
    )


class EyeRenderer:
    """Renders two animated cartoon/geometric eyes tracking a normalized gaze target."""

    def __init__(
        self,
        config: Optional[RendererConfig] = None,
        on_toggle_flip_x: Optional[Callable[[], bool]] = None,
        on_toggle_flip_y: Optional[Callable[[], bool]] = None,
        on_toggle_debug: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self.config = config or RendererConfig()
        self._on_toggle_flip_x = on_toggle_flip_x
        self._on_toggle_flip_y = on_toggle_flip_y
        self._on_toggle_debug = on_toggle_debug

        self._screen: Optional[pygame.Surface] = None
        self._clock: Optional[pygame.time.Clock] = None
        self._font: Optional[pygame.font.Font] = None
        self._font_small: Optional[pygame.font.Font] = None

        self._width = self.config.window_size[0]
        self._height = self.config.window_size[1]
        self._debug = self.config.debug

        # Pre-rendered supersampled eye assets
        self._eye_w = 0
        self._eye_h = 0
        self._pupil_r = 0
        self._pupil_margin = 0
        self._eye_centers: tuple[tuple[int, int], tuple[int, int]] = ((0, 0), (0, 0))
        self._sclera_mask_full: Optional[pygame.Surface] = None
        self._pupil_surf: Optional[pygame.Surface] = None
        self._glint_surf: Optional[pygame.Surface] = None
        self._eye_buf: Optional[pygame.Surface] = None

        # Smoothed gaze state in [-1.0, 1.0] and smoothed estimated distance (meters)
        self._gx = 0.0
        self._gy = 0.0
        self._est_dist_m = 1.2
        self._target_x = 0.0
        self._target_y = 0.0
        self._target_dist_m = 1.2
        self._in_idle = True
        self._start_time = 0.0
        self._next_idle_glance_time = 0.0
        self._idle_at_center = True

        # Blink animation state
        self._blink_openness = 1.0  # 1.0 = fully open, 0.0 = closed
        self._blink_state = "open"  # open | closing | closed | opening | pause
        self._blink_timer = 0.0
        self._next_blink_time = 0.0
        self._double_blink_pending = False

        # Brief status toast (shown when toggling X/Y/D live)
        self._toast_text = ""
        self._toast_until = 0.0

    def init(self) -> None:
        """Initialize Pygame display, cursor visibility, fonts, and eye geometry."""
        # Avoid audio device probing inside headless/Docker environments
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption(self.config.window_title)

        if self.config.fullscreen:
            flags = pygame.FULLSCREEN | pygame.DOUBLEBUF
            self._screen = pygame.display.set_mode((0, 0), flags)
        else:
            flags = pygame.DOUBLEBUF
            self._screen = pygame.display.set_mode(self.config.window_size, flags)

        pygame.mouse.set_visible(False)
        self._width, self._height = self._screen.get_size()
        self._clock = pygame.time.Clock()
        self._font = pygame.font.SysFont("dejavusansmono", 16)
        self._font_small = pygame.font.SysFont("dejavusansmono", 13)

        self._build_eye_assets()

        now = time.monotonic()
        self._start_time = now
        self._next_blink_time = now + random.uniform(
            self.config.blink_interval_min, self.config.blink_interval_max
        )
        self._next_idle_glance_time = now + random.uniform(2.5, 4.5)

    def shutdown(self) -> None:
        """Restore cursor and quit Pygame cleanly."""
        try:
            pygame.mouse.set_visible(True)
        except Exception:
            pass
        pygame.quit()

    def _build_eye_assets(self) -> None:
        """Build 2x supersampled anti-aliased sclera mask and glossy pupil sprites."""
        w, h = self._width, self._height

        # Proportions tailored for 1280x720 landscape (7" Pi Touch Display 2)
        self._eye_w = int(round(min(w * 0.28, h * 0.50)))
        self._eye_h = int(round(min(h * 0.63, self._eye_w * 1.26)))
        self._pupil_r = int(round(self._eye_w * 0.255))
        self._pupil_margin = max(12, int(round(self._eye_w * 0.08)))

        offset_x = int(round(w * 0.215))
        center_y = int(round(h * 0.50))
        self._eye_centers = (
            (w // 2 - offset_x, center_y),
            (w // 2 + offset_x, center_y),
        )

        # Reusable compositing surface per eye
        self._eye_buf = pygame.Surface((self._eye_w, self._eye_h), pygame.SRCALPHA)

        # 2x supersampled white alpha mask (RGB=255 everywhere so BLEND_RGBA_MIN only masks alpha)
        scale = 2
        hi_w, hi_h = self._eye_w * scale, self._eye_h * scale
        hi_mask = pygame.Surface((hi_w, hi_h), pygame.SRCALPHA)
        hi_mask.fill((255, 255, 255, 0))
        radius = int(round(hi_w * 0.45))
        pygame.draw.rect(
            hi_mask,
            (255, 255, 255, 255),
            pygame.Rect(0, 0, hi_w, hi_h),
            border_radius=radius,
        )
        self._sclera_mask_full = pygame.transform.smoothscale(
            hi_mask, (self._eye_w, self._eye_h)
        )

        # 2x supersampled dark pupil (iris + core), separate from corneal glints so
        # highlights can shift subtly relative to the pupil like a 3D curved cornea.
        pr = self._pupil_r
        p_size = pr * 2 + 4
        hi_p_size = p_size * scale
        hi_pupil = pygame.Surface((hi_p_size, hi_p_size), pygame.SRCALPHA)
        hi_pupil.fill((0, 0, 0, 0))

        cx = hi_p_size // 2
        cy = hi_p_size // 2
        hi_r = pr * scale

        # Outer dark pupil rim + deep core
        pygame.draw.circle(hi_pupil, (*self.config.pupil_outer_color, 255), (cx, cy), hi_r)
        pygame.draw.circle(
            hi_pupil,
            (*self.config.pupil_inner_color, 255),
            (cx, cy),
            int(round(hi_r * 0.88)),
        )
        self._pupil_surf = pygame.transform.smoothscale(hi_pupil, (p_size, p_size))

        # Separate 2x supersampled corneal specular highlights
        hi_glint = pygame.Surface((hi_p_size, hi_p_size), pygame.SRCALPHA)
        hi_glint.fill((0, 0, 0, 0))

        # Main glossy upper-right highlight
        hl1_x = int(round(cx + hi_r * 0.30))
        hl1_y = int(round(cy - hi_r * 0.32))
        hl1_r = max(3, int(round(hi_r * 0.24)))
        pygame.draw.circle(hi_glint, (255, 255, 255, 245), (hl1_x, hl1_y), hl1_r)

        # Secondary soft lower-left glint
        hl2_x = int(round(cx - hi_r * 0.27))
        hl2_y = int(round(cy + hi_r * 0.29))
        hl2_r = max(2, int(round(hi_r * 0.095)))
        pygame.draw.circle(hi_glint, (255, 255, 255, 190), (hl2_x, hl2_y), hl2_r)

        self._glint_surf = pygame.transform.smoothscale(hi_glint, (p_size, p_size))

    def process_events(self) -> bool:
        """Handle keyboard and touch/mouse exit & calibration events. Returns False to quit."""
        corner_px = max(100, int(round(min(self._width, self._height) * 0.16)))

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return False
                if event.key == pygame.K_x and self._on_toggle_flip_x is not None:
                    new_val = self._on_toggle_flip_x()
                    self._show_toast(f"Horizontal flip (X): {'ON' if new_val else 'OFF'}")
                elif event.key == pygame.K_y and self._on_toggle_flip_y is not None:
                    new_val = self._on_toggle_flip_y()
                    self._show_toast(f"Vertical flip (Y): {'ON' if new_val else 'OFF'}")
                elif event.key == pygame.K_d:
                    self._debug = not self._debug
                    if self._on_toggle_debug is not None:
                        self._on_toggle_debug(self._debug)
                    self._show_toast(f"Debug overlay: {'ON' if self._debug else 'OFF'}")

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if mx >= self._width - corner_px and my <= corner_px:
                    return False

            elif event.type == pygame.FINGERDOWN:
                tx = event.x * self._width
                ty = event.y * self._height
                if tx >= self._width - corner_px and ty <= corner_px:
                    return False

        return True

    def _show_toast(self, text: str, duration: float = 1.8) -> None:
        self._toast_text = text
        self._toast_until = time.monotonic() + duration

    def update(self, dt: float, observation: GazeObservation) -> None:
        """Advance gaze smoothing, idle behavior, and blink animation."""
        dt = _clamp(dt, 0.0, 0.1)
        now = time.monotonic()

        # Determine tracking vs idle state
        has_seen_face = observation.last_seen_time > 0.0
        time_since_seen = (
            (now - observation.last_seen_time) if has_seen_face else (now - self._start_time)
        )

        if observation.detected:
            self._in_idle = False
            self._target_x = _clamp(observation.tx + self.config.gaze_offset_x, -1.0, 1.0)
            self._target_y = _clamp(observation.ty + self.config.gaze_offset_y, -1.0, 1.0)
            self._target_dist_m = self._estimate_distance_m(observation.face_size)
            tau = self.config.track_smoothing_tau
        elif has_seen_face and time_since_seen <= self.config.idle_timeout_sec:
            # Brief occlusion: hold current target smoothly before entering idle
            self._in_idle = False
            tau = self.config.track_smoothing_tau * 1.4
        else:
            if not self._in_idle:
                # Just entered idle (>idle_timeout_sec without face): smoothly recenter first
                self._in_idle = True
                self._idle_at_center = True
                self._target_x = 0.0
                self._target_y = 0.0
                self._target_dist_m = 1.5
                self._next_idle_glance_time = now + random.uniform(2.2, 4.2)
            elif now >= self._next_idle_glance_time:
                if self._idle_at_center and random.random() < 0.65:
                    # Subtle occasional glance
                    self._target_x = random.uniform(-0.36, 0.36)
                    self._target_y = random.uniform(-0.18, 0.16)
                    self._target_dist_m = 1.5
                    self._idle_at_center = False
                    self._next_idle_glance_time = now + random.uniform(1.4, 2.8)
                else:
                    # Smoothly return to center
                    self._target_x = 0.0
                    self._target_y = 0.0
                    self._target_dist_m = 1.5
                    self._idle_at_center = True
                    self._next_idle_glance_time = now + random.uniform(2.5, 5.2)
            tau = self.config.idle_smoothing_tau

        # Frame-rate-independent exponential smoothing
        alpha = 1.0 - math.exp(-dt / max(tau, 1e-4))
        self._gx += (self._target_x - self._gx) * alpha
        self._gy += (self._target_y - self._gy) * alpha
        dist_alpha = 1.0 - math.exp(-dt / max(tau * 2.0, 1e-4))
        self._est_dist_m += (self._target_dist_m - self._est_dist_m) * dist_alpha

        self._update_blink(dt, now)

    def _estimate_distance_m(self, face_size: float) -> float:
        """Estimate approximate face distance in meters from relative face width."""
        if face_size <= 0.015:
            return 1.2
        tan_half_hfov = math.tan(math.radians(self.config.camera_hfov_deg * 0.5))
        dist = self.config.face_width_m / (2.0 * face_size * max(tan_half_hfov, 1e-4))
        return _clamp(dist, 0.25, 3.0)

    def _compute_eye_vectors(self) -> tuple[tuple[float, float], tuple[float, float], float, float]:
        """Project smoothed (gx, gy, dist) into per-eye 3D spherical look vectors.

        Returns ((ux_left, uy_left), (ux_right, uy_right), ux_center, uy_center) where
        each component is the sine of the 3D gaze angle on the eyeball sphere.
        """
        tan_half_hfov = math.tan(math.radians(self.config.camera_hfov_deg * 0.5))
        tan_half_vfov = tan_half_hfov / max(self.config.camera_aspect, 1e-4)

        z_m = max(0.25, self._est_dist_m)
        x_m = self._gx * z_m * tan_half_hfov
        y_m = self._gy * z_m * tan_half_vfov

        # Center unit vector (used for subtle whole-eye parallax shift)
        c_norm = math.sqrt(x_m * x_m + y_m * y_m + z_m * z_m)
        ux_c = x_m / c_norm
        uy_c = y_m / c_norm

        # Independent left/right eye look vectors produce natural 3D vergence
        half_ipd = 0.5 * self.config.eye_separation_m * self.config.vergence_scale
        eye_vecs: list[tuple[float, float]] = []
        for eye_x in (-half_ipd, half_ipd):
            dx = x_m - eye_x
            dy = y_m
            norm = math.sqrt(dx * dx + dy * dy + z_m * z_m)
            eye_vecs.append((dx / norm, dy / norm))

        return eye_vecs[0], eye_vecs[1], ux_c, uy_c

    def _update_blink(self, dt: float, now: float) -> None:
        close_dur = 0.075
        hold_dur = 0.030
        open_dur = 0.115
        double_gap = 0.130

        if self._blink_state == "open":
            self._blink_openness = 1.0
            if now >= self._next_blink_time:
                self._blink_state = "closing"
                self._blink_timer = 0.0
                self._double_blink_pending = random.random() < 0.12

        elif self._blink_state == "closing":
            self._blink_timer += dt
            t = _clamp(self._blink_timer / close_dur, 0.0, 1.0)
            # Smooth ease-in closure
            self._blink_openness = 1.0 - (t * t)
            if t >= 1.0:
                self._blink_openness = 0.0
                self._blink_state = "closed"
                self._blink_timer = 0.0

        elif self._blink_state == "closed":
            self._blink_openness = 0.0
            self._blink_timer += dt
            if self._blink_timer >= hold_dur:
                self._blink_state = "opening"
                self._blink_timer = 0.0

        elif self._blink_state == "opening":
            self._blink_timer += dt
            t = _clamp(self._blink_timer / open_dur, 0.0, 1.0)
            # Smooth ease-out opening
            self._blink_openness = 1.0 - (1.0 - t) * (1.0 - t)
            if t >= 1.0:
                self._blink_openness = 1.0
                if self._double_blink_pending:
                    self._double_blink_pending = False
                    self._blink_state = "pause"
                    self._blink_timer = 0.0
                else:
                    self._blink_state = "open"
                    self._next_blink_time = now + random.uniform(
                        self.config.blink_interval_min, self.config.blink_interval_max
                    )

        elif self._blink_state == "pause":
            self._blink_openness = 1.0
            self._blink_timer += dt
            if self._blink_timer >= double_gap:
                self._blink_state = "closing"
                self._blink_timer = 0.0

    def render(self, observation: GazeObservation) -> float:
        """Render one frame and return delta time (seconds) capped to target FPS."""
        assert self._screen is not None
        assert self._clock is not None

        self._screen.fill(self.config.bg_color)
        self._draw_eyes()

        if self._debug:
            self._draw_debug_overlay(observation)

        if self._toast_text and time.monotonic() < self._toast_until:
            self._draw_toast(self._toast_text)

        pygame.display.flip()
        return self._clock.tick(self.config.target_fps) / 1000.0

    def _draw_eyes(self) -> None:
        assert self._screen is not None
        assert self._eye_buf is not None
        assert self._sclera_mask_full is not None
        assert self._pupil_surf is not None
        assert self._glint_surf is not None

        left_vec, right_vec, ux_c, uy_c = self._compute_eye_vectors()
        eye_vecs = (left_vec, right_vec)

        max_dx = max(0.0, (self._eye_w * 0.5) - self._pupil_r - self._pupil_margin)
        max_dy = max(0.0, (self._eye_h * 0.5) - self._pupil_r - self._pupil_margin)

        # Subtle parallax shift of the sclera so head engagement feels alive without
        # pushing the eyes into the screen corners.
        min_edge_margin = max(24, int(round(min(self._width, self._height) * 0.04)))
        left_cx = self._eye_centers[0][0]
        right_cx = self._eye_centers[1][0]
        center_y = self._eye_centers[0][1]

        avail_shift_x = max(
            0.0,
            min(
                left_cx - (self._eye_w * 0.5) - min_edge_margin,
                self._width - (right_cx + (self._eye_w * 0.5)) - min_edge_margin,
            ),
        )
        avail_shift_y = max(
            0.0,
            min(
                center_y - (self._eye_h * 0.5) - min_edge_margin,
                self._height - (center_y + (self._eye_h * 0.5)) - min_edge_margin,
            ),
        )

        shift_gain = max(0.0, self.config.sclera_shift_gain)
        shift_x = int(round(ux_c * min(self._width * shift_gain, avail_shift_x)))
        shift_y = int(round(uy_c * min(self._height * shift_gain * 1.1, avail_shift_y)))

        # Current vertical aperture for natural blinking
        min_blink_h = max(8, int(round(self._eye_h * 0.022)))
        cur_h = int(round(_lerp(min_blink_h, self._eye_h, self._blink_openness)))
        cur_h = max(min_blink_h, min(self._eye_h, cur_h))
        y_off = (self._eye_h - cur_h) // 2

        if cur_h == self._eye_h:
            cur_mask = self._sclera_mask_full
        else:
            cur_mask = pygame.transform.smoothscale(
                self._sclera_mask_full, (self._eye_w, cur_h)
            )

        # Slightly soften sclera luminance when nearly closed for a clean eyelid line
        lid_blend = _clamp(self._blink_openness / 0.18, 0.0, 1.0)
        sclera_rgb = _lerp_color(
            self.config.closed_lid_color, self.config.sclera_color, lid_blend
        )

        half_w = self._eye_w // 2
        half_h = self._eye_h // 2
        base_pw, base_ph = self._pupil_surf.get_size()
        gw, gh = self._glint_surf.get_size()
        clip_rect = pygame.Rect(0, y_off, self._eye_w, cur_h)

        # Render each eye with its own 3D look vector (vergence + foreshortening + corneal glint)
        for (cx, cy), (ux, uy) in zip(self._eye_centers, eye_vecs):
            # Scale 3D sin(angle) by gaze_gain and clamp smoothly inside the sclera ellipse
            ex = ux * self.config.gaze_gain
            ey = uy * self.config.gaze_gain
            mag = math.hypot(ex, ey)
            if mag > 0.92:
                scale = 0.92 / mag
                ex *= scale
                ey *= scale

            pupil_dx = ex * max_dx
            pupil_dy = ey * max_dy

            self._eye_buf.set_clip(None)
            self._eye_buf.fill((0, 0, 0, 0))
            self._eye_buf.set_clip(clip_rect)
            self._eye_buf.fill((*sclera_rgb, 255), clip_rect)

            if self._blink_openness > 0.06:
                # Subtle 3D spherical foreshortening: iris narrows by cos(angle) off-axis
                cos_x = math.sqrt(max(0.45, 1.0 - ux * ux))
                cos_y = math.sqrt(max(0.45, 1.0 - uy * uy))
                draw_pw = max(8, int(round(base_pw * _lerp(1.0, cos_x, 0.8))))
                draw_ph = max(8, int(round(base_ph * _lerp(1.0, cos_y, 0.8))))

                if draw_pw == base_pw and draw_ph == base_ph:
                    pupil_draw = self._pupil_surf
                else:
                    pupil_draw = pygame.transform.smoothscale(
                        self._pupil_surf, (draw_pw, draw_ph)
                    )

                pupil_left = int(round((self._eye_w * 0.5) + pupil_dx - (draw_pw * 0.5)))
                pupil_top = int(round((self._eye_h * 0.5) + pupil_dy - (draw_ph * 0.5)))
                self._eye_buf.blit(pupil_draw, (pupil_left, pupil_top))

                # Corneal glint moves slower than the pupil (curved-dome reflection cue)
                glint_left = int(round((self._eye_w * 0.5) + pupil_dx * 0.55 - (gw * 0.5)))
                glint_top = int(round((self._eye_h * 0.5) + pupil_dy * 0.55 - (gh * 0.5)))
                self._eye_buf.blit(self._glint_surf, (glint_left, glint_top))

            self._eye_buf.blit(cur_mask, (0, y_off), special_flags=pygame.BLEND_RGBA_MIN)
            self._eye_buf.set_clip(None)

            self._screen.blit(
                self._eye_buf,
                (cx - half_w + shift_x, cy - half_h + shift_y),
            )

    def _draw_debug_overlay(self, obs: GazeObservation) -> None:
        assert self._screen is not None
        assert self._clock is not None
        assert self._font is not None
        assert self._font_small is not None

        margin = 16
        preview_w = 256
        preview_h = 180
        px = margin
        py = self._height - preview_h - margin

        # Background card behind camera preview + telemetry
        panel_w = preview_w + 250
        panel_h = preview_h + 16
        panel_surf = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        panel_surf.fill((8, 10, 16, 205))
        pygame.draw.rect(
            panel_surf, (70, 82, 105, 220), panel_surf.get_rect(), width=1, border_radius=8
        )
        self._screen.blit(panel_surf, (px - 8, py - 8))

        # Camera preview surface (preserving aspect ratio inside preview_w x preview_h)
        preview_rect = pygame.Rect(px, py, preview_w, preview_h)
        pygame.draw.rect(self._screen, (20, 24, 34), preview_rect)

        frame_rgb = obs.debug_frame_rgb
        if frame_rgb is not None:
            fh, fw = frame_rgb.shape[:2]
            scale = min(preview_w / float(max(1, fw)), preview_h / float(max(1, fh)))
            draw_w = max(1, int(round(fw * scale)))
            draw_h = max(1, int(round(fh * scale)))
            draw_x = px + (preview_w - draw_w) // 2
            draw_y = py + (preview_h - draw_h) // 2

            cam_surf = pygame.image.frombuffer(frame_rgb.tobytes(), (fw, fh), "RGB")
            if obs.flip_x or obs.flip_y:
                cam_surf = pygame.transform.flip(cam_surf, obs.flip_x, obs.flip_y)
            cam_surf = pygame.transform.smoothscale(cam_surf, (draw_w, draw_h))
            self._screen.blit(cam_surf, (draw_x, draw_y))

            # Draw tracked face box derived from /vision/face_position (tx, ty, face_size)
            if obs.detected:
                cx = int(round(draw_x + (obs.tx + 1.0) * 0.5 * draw_w))
                cy = int(round(draw_y + (obs.ty + 1.0) * 0.5 * draw_h))
                r = max(8, int(round(obs.face_size * draw_w * 0.5)))
                face_rect = pygame.Rect(cx - r, cy - r, r * 2, r * 2).clip(
                    pygame.Rect(draw_x, draw_y, draw_w, draw_h)
                )
                if face_rect.width > 0 and face_rect.height > 0:
                    pygame.draw.rect(self._screen, (60, 235, 130), face_rect, width=2)
                pygame.draw.circle(self._screen, (60, 235, 130), (cx, cy), 3)
        else:
            lbl = self._font_small.render("Waiting for camera...", True, (170, 180, 195))
            self._screen.blit(
                lbl,
                (px + (preview_w - lbl.get_width()) // 2, py + (preview_h - lbl.get_height()) // 2),
            )

        pygame.draw.rect(self._screen, (110, 125, 150), preview_rect, width=1)

        # Telemetry text beside preview
        tx_x = px + preview_w + 14
        ty_y = py + 4
        render_fps = self._clock.get_fps()
        state_str = "TRACKING" if obs.detected else ("IDLE" if self._in_idle else "HOLD")
        state_col = (80, 240, 140) if obs.detected else (175, 195, 225)

        lines = [
            (f"STATE : {state_str}", state_col),
            (f"RENDER: {render_fps:5.1f} FPS", (225, 232, 242)),
            (f"FACE  : {obs.face_topic_fps:5.1f} Hz", (225, 232, 242)),
            (f"TARGET: ({obs.tx:+.2f}, {obs.ty:+.2f})", (185, 215, 250)),
            (f"GAZE  : ({self._gx:+.2f}, {self._gy:+.2f})", (185, 215, 250)),
            (f"DIST  : {self._est_dist_m:4.2f} m (sz={obs.face_size:.2f})", (200, 210, 225)),
            (
                f"FLIP  : X={'ON' if obs.flip_x else 'OFF'}  Y={'ON' if obs.flip_y else 'OFF'}",
                (235, 210, 130),
            ),
            ("[X/Y] Flip  [D] Debug", (145, 158, 180)),
            ("[Q/ESC/Top-Right] Quit", (145, 158, 180)),
        ]

        for idx, (text, color) in enumerate(lines):
            font = self._font if idx < 1 else self._font_small
            surf = font.render(text, True, color)
            self._screen.blit(surf, (tx_x, ty_y))
            ty_y += 22 if idx == 0 else 19

        # Subtle top-right exit corner hint in debug mode
        hint = self._font_small.render("TAP HERE TO EXIT", True, (150, 165, 190))
        self._screen.blit(hint, (self._width - hint.get_width() - 14, 12))

    def _draw_toast(self, text: str) -> None:
        assert self._screen is not None
        assert self._font is not None

        surf = self._font.render(text, True, (235, 240, 250))
        pad_x, pad_y = 14, 8
        box = pygame.Surface(
            (surf.get_width() + pad_x * 2, surf.get_height() + pad_y * 2), pygame.SRCALPHA
        )
        box.fill((18, 24, 36, 210))
        pygame.draw.rect(box, (95, 115, 150, 220), box.get_rect(), width=1, border_radius=6)
        box.blit(surf, (pad_x, pad_y))
        self._screen.blit(box, ((self._width - box.get_width()) // 2, 20))
