from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from locality.workloads.workload_events import WorkloadEventLogger


WEBGL_STRESS_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Locality WebGL Stress</title>
  <style>
    html, body, canvas { margin: 0; width: 100%; height: 100%; overflow: hidden; background: #050505; }
    #status { position: fixed; left: 12px; top: 10px; color: #d8f3dc; font: 13px system-ui, sans-serif; }
  </style>
</head>
<body>
  <canvas id="gl"></canvas>
  <div id="status">Locality WebGL stress running</div>
  <script>
    const canvas = document.getElementById("gl");
    const gl = canvas.getContext("webgl2", { powerPreference: "high-performance", antialias: false });
    const status = document.getElementById("status");
    if (!gl) {
      status.textContent = "WebGL2 unavailable";
      throw new Error("WebGL2 unavailable");
    }
    const vertexSource = `#version 300 es
      precision highp float;
      const vec2 positions[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
      void main() { gl_Position = vec4(positions[gl_VertexID], 0.0, 1.0); }
    `;
    const fragmentSource = `#version 300 es
      precision highp float;
      uniform vec2 u_resolution;
      uniform float u_time;
      out vec4 outColor;
      void main() {
        vec2 p = (gl_FragCoord.xy * 2.0 - u_resolution.xy) / max(u_resolution.x, u_resolution.y);
        float acc = 0.0;
        vec2 z = p;
        for (int i = 0; i < 900; i++) {
          float f = float(i);
          z = vec2(
            sin(z.x * z.y + u_time * 0.021 + f * 0.013),
            cos(z.x - z.y + u_time * 0.017 + f * 0.011)
          ) + p * 0.997;
          acc += dot(z, z) * 0.00037 + sin(f + z.x * 8.0) * 0.00019;
        }
        outColor = vec4(fract(acc), fract(acc * 1.7), fract(acc * 2.3), 1.0);
      }
    `;
    function compile(type, source) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        throw new Error(gl.getShaderInfoLog(shader));
      }
      return shader;
    }
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, vertexSource));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragmentSource));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(program));
    }
    gl.useProgram(program);
    const resolutionLoc = gl.getUniformLocation(program, "u_resolution");
    const timeLoc = gl.getUniformLocation(program, "u_time");
    function resize() {
      const scale = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(innerWidth * scale));
      canvas.height = Math.max(1, Math.floor(innerHeight * scale));
      gl.viewport(0, 0, canvas.width, canvas.height);
    }
    addEventListener("resize", resize);
    resize();
    let frames = 0;
    let last = performance.now();
    function frame(now) {
      frames += 1;
      if (now - last > 1000) {
        status.textContent = `Locality WebGL stress running - ${frames} fps`;
        frames = 0;
        last = now;
      }
      gl.uniform2f(resolutionLoc, canvas.width, canvas.height);
      gl.uniform1f(timeLoc, now * 0.001);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  </script>
</body>
</html>
"""


@dataclass(frozen=True, slots=True)
class WebglStressConfig:
    duration_sec: float = 30.0
    instances: int = 1
    browser_path: Path | None = None
    workload_name: str = "webgl_stress"
    job_id: str = "webgl-0"


@dataclass(frozen=True, slots=True)
class WebglStressResult:
    browser_path: Path
    duration_sec: float
    success: bool
    error: str | None = None


def find_browser_path() -> Path | None:
    for executable in ("msedge", "chrome"):
        found = shutil.which(executable)
        if found:
            return Path(found)

    candidates = [
        Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
        Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe"),
        Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
        Path("C:/Program Files (x86)/Google/Chrome/Application/chrome.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def write_webgl_stress_html(path: Path) -> None:
    path.write_text(WEBGL_STRESS_HTML, encoding="utf-8")


def _terminate_process_tree(process: subprocess.Popen[bytes]) -> None:
    if sys.platform.startswith("win"):
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
        return
    process.terminate()


def run_webgl_stress(
    *,
    db_path: Path,
    run_id: str,
    config: WebglStressConfig,
) -> WebglStressResult:
    if config.duration_sec <= 0:
        raise ValueError("duration_sec must be greater than zero")
    if config.instances <= 0:
        raise ValueError("instances must be greater than zero")

    browser_path = config.browser_path or find_browser_path()
    if browser_path is None:
        raise RuntimeError("No Edge or Chrome browser found for WebGL stress workload.")

    logger = WorkloadEventLogger(db_path, run_id)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="locality-webgl-") as tmpdir:
        tmp_path = Path(tmpdir)
        html_path = tmp_path / "webgl_stress.html"
        profile_path = tmp_path / "profile"
        write_webgl_stress_html(html_path)

        logger.log(
            "workload_start",
            workload_name=config.workload_name,
            workload_class="webgl",
            metadata={
                "duration_sec": config.duration_sec,
                "browser_path": str(browser_path),
                "instances": config.instances,
            },
        )
        logger.log(
            "job_start",
            job_id=config.job_id,
            workload_name=config.workload_name,
            workload_class="webgl",
            metadata={
                "duration_sec": config.duration_sec,
                "browser_path": str(browser_path),
                "instances": config.instances,
            },
        )
        processes: list[subprocess.Popen[bytes]] = []
        for instance_index in range(config.instances):
            instance_profile_path = profile_path / str(instance_index)
            args = [
                str(browser_path),
                f"--user-data-dir={instance_profile_path}",
                "--no-first-run",
                "--new-window",
                "--disable-background-timer-throttling",
                "--disable-backgrounding-occluded-windows",
                "--disable-renderer-backgrounding",
                "--use-angle=d3d11",
            ]
            if config.instances > 1:
                args.extend(
                    [
                        "--window-size=900,700",
                        f"--window-position={instance_index * 80},{instance_index * 80}",
                    ]
                )
            args.append(html_path.as_uri())
            processes.append(subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        success = True
        error: str | None = None
        try:
            time.sleep(config.duration_sec)
        except Exception as exc:
            success = False
            error = str(exc)
            raise
        finally:
            for process in processes:
                _terminate_process_tree(process)
            elapsed_sec = time.monotonic() - started
            logger.log(
                "job_end",
                job_id=config.job_id,
                workload_name=config.workload_name,
                workload_class="webgl",
                latency_ms=elapsed_sec * 1000.0,
                success=success,
                metadata={"duration_sec": config.duration_sec, "error": error},
            )
            logger.log(
                "workload_end",
                workload_name=config.workload_name,
                workload_class="webgl",
                success=success,
                metadata={"elapsed_sec": elapsed_sec, "error": error},
            )

    return WebglStressResult(
        browser_path=browser_path,
        duration_sec=time.monotonic() - started,
        success=success,
        error=error,
    )
