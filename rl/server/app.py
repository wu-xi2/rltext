"""Flask HTTP server for face recognition with MCU serial output.

Endpoints
---------

``POST /recognize``
    Upload an image (multipart/form-data, field ``image``).  Returns JSON
    with detection results and simultaneously sends a command to the MCU
    via serial.

``GET /stream``
    MJPEG video stream.  Opens the default camera, annotates every frame
    with bounding boxes / identities, and streams it as ``multipart/x-mixed-replace``.
    Useful for testing in a browser.

``GET /status``
    Health check — returns server config and database summary.
"""

from __future__ import annotations

import io
import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

from face_recognition import FaceDatabase, FaceDetector, FaceRecognitionPipeline

from .command import CommandBuilder
from .serial_bridge import SerialBridge

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Globals (initialised in create_app)
# ---------------------------------------------------------------------------

_pipeline: Optional[FaceRecognitionPipeline] = None
_database: Optional[FaceDatabase] = None
_bridge: Optional[SerialBridge] = None
_command_builder: Optional[CommandBuilder] = None
_capture_detector = None  # lenient MTCNN for /register


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app(
    db_path: Optional[str] = None,
    serial_port: Optional[str] = None,
    serial_baudrate: int = 115200,
    serial_mock: bool = False,
    threshold: float = 0.93,
    device: Optional[str] = None,
) -> Flask:
    """Build and configure the Flask application.

    Args:
        db_path: Path to faces.json database.
        serial_port: MCU serial device (e.g. COM3, /dev/ttyUSB0).
        serial_baudrate: Baud rate for MCU communication.
        serial_mock: If True, serial commands print to stdout.
        threshold: Face match threshold.
        device: Compute device (cpu / cuda / mps).
    """
    global _pipeline, _database, _bridge, _command_builder

    app = Flask(__name__)

    # ------------------------------------------------------------------
    # Initialise components
    # ------------------------------------------------------------------
    _database = FaceDatabase(db_path) if db_path else FaceDatabase()
    if db_path and _database.size > 0:
        logger.info("Loaded %d identities from %s", _database.size, db_path)

    _pipeline = FaceRecognitionPipeline(
        database=_database,
        device=device,
        match_threshold=threshold,
    )

    _bridge = SerialBridge(
        port=serial_port,
        baudrate=serial_baudrate,
        mock=serial_mock,
    )
    _bridge.open()

    # Lenient detector for capture — lower MTCNN thresholds
    global _capture_detector
    _capture_detector = FaceDetector(
        device=device,
        min_face_size=30,
        thresholds=(0.5, 0.6, 0.6),  # more lenient than default (0.6,0.7,0.7)
        keep_all=False,
    )

    _command_builder = CommandBuilder()

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    @app.route("/")
    def index():
        """Landing page with links to available endpoints."""
        return """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Face Recognition Server</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { font-family: -apple-system, sans-serif; max-width:520px; margin:40px auto; padding:16px; background:#111; color:#eee; }
  h1 { font-size:1.3em; margin-bottom:20px; text-align:center; }
  .card { background:#1e1e1e; border-radius:10px; padding:16px; margin:10px 0; }
  .card strong { display:block; font-size:0.85em; color:#888; margin-bottom:4px; }
  .card a { color:#4da6ff; font-size:1.1em; text-decoration:none; }
  .card a:hover { text-decoration:underline; }
  .card small { color:#666; }
  .card code { background:#333; padding:1px 5px; border-radius:3px; font-size:0.85em; }
  .tag { display:inline-block; padding:2px 8px; border-radius:4px; font-size:0.7em; font-weight:bold; margin-right:4px; }
  .tag-get { background:#1a5c1a; color:#4c4; }
  .tag-post { background:#5c4a1a; color:#ec4; }
</style></head>
<body>
<h1>🧑‍💻 Face Recognition Server</h1>

<div class="card">
  <strong>状态</strong>
  <a href="/status">/status</a><br>
  <small>服务器状态 & 已知身份列表</small>
</div>

<div class="card">
  <strong>🎥 摄像头采集人脸</strong>
  <a href="/capture" style="color:#4c4;">/capture ← 点这里</a><br>
  <small>浏览器打开摄像头，一键采集人脸注册</small>
</div>

<div class="card">
  <strong>📸 上传图片识别</strong>
  <code>POST /recognize</code><br>
  <small>curl -F image=@photo.jpg /recognize</small>
</div>

<div class="card">
  <strong>📹 实时视频流</strong>
  <a href="/stream">/stream</a><br>
  <small>MJPEG 实时识别视频流</small>
</div>
</body>
</html>"""

    @app.route("/capture")
    def capture_page():
        """Webcam-based face capture page (manual snap mode)."""
        return r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Face Capture</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { font-family:-apple-system,sans-serif; background:#111; color:#eee; text-align:center; padding:10px; }
  video { border-radius:10px; max-width:100%; border:3px solid #555; transition:border-color .2s; }
  .bar { margin:10px auto; max-width:400px; height:12px; background:#333; border-radius:6px; overflow:hidden; }
  .bar-fill { height:100%; background:#4c4; width:0%; transition:width .3s; }
  button { padding:16px 36px; border:none; border-radius:12px; font-size:1.1em; cursor:pointer; margin:6px; font-weight:bold; }
  .btn-go { background:#1a6b1a; color:#fff; }
  .btn-snap { background:#e65100; color:#fff; font-size:1.3em; padding:20px 50px; }
  .btn-snap:hover:not(:disabled) { background:#ff6d00; }
  .btn-snap:disabled { opacity:0.3; cursor:default; }
  .btn-end { background:#555; color:#ccc; }
  input, select { padding:10px; border-radius:8px; border:1px solid #555; background:#222; color:#eee; font-size:1em; }
  input { width:140px; text-align:center; }
  .status { font-size:1em; margin:8px 0; min-height:1.3em; }
  .ok { color:#4c4; } .warn { color:#ec4; } .err { color:#e44; }
  .count { font-size:1.4em; font-weight:bold; }
</style></head>
<body>
<h2 style="margin-bottom:4px;">📸 人脸采集</h2>

<div style="margin:8px 0;">
  <input id="name" type="text" placeholder="输入姓名" value="" autofocus>
  <select id="target">
    <option value="5">5张</option><option value="10" selected>10张</option><option value="15">15张</option><option value="20">20张</option>
  </select>
</div>

<div id="beforeStart">
  <button id="btnStart" class="btn-go">▶ 开始</button>
  <div class="hint" style="font-size:0.75em;color:#666;margin-top:4px;">允许摄像头后，对准人脸点"拍照"按钮</div>
</div>

<div id="afterStart" style="display:none;">
  <button id="btnSnap" class="btn-snap">📷 拍照</button>
  <br>
  <button id="btnStop" class="btn-end">✓ 完成并保存</button>
</div>

<div class="bar"><div id="barFill" class="bar-fill"></div></div>
<div id="msg" class="status"><span class="warn">输入姓名后点击"开始"</span></div>

<video id="video" autoplay playsinline style="display:none;"></video>
<canvas id="canvas" style="display:none;"></canvas>

<script>
var video=document.getElementById('video'), canvas=document.getElementById('canvas'), ctx=canvas.getContext('2d');
var stream=null, running=false, count=0, target=10, pname='', sending=false;

function el(id){return document.getElementById(id);}
function setMsg(t,c){var m=el('msg');m.textContent=t;m.className='status '+(c||'');}

el('btnStart').addEventListener('click',async function(){
  pname=el('name').value.trim();
  if(!pname){alert('请输入姓名');return;}
  target=parseInt(el('target').value); count=0;
  try{
    stream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480,facingMode:'user'}});
    video.srcObject=stream; video.style.display='block';
    canvas.width=640; canvas.height=480;
    el('beforeStart').style.display='none'; el('afterStart').style.display='block';
    el('barFill').style.width='0%'; setMsg('对准人脸，点击拍照按钮 0/'+target,'warn');
    running=true; tick();
  }catch(e){setMsg('摄像头不可用: '+e.message,'err');}
});

el('btnStop').addEventListener('click',function(){stopAll();});
el('btnSnap').addEventListener('click',function(){doCapture();});

function stopAll(){
  running=false;
  if(stream){stream.getTracks().forEach(function(t){t.stop()});stream=null;}
  video.style.display='none'; el('beforeStart').style.display='block'; el('afterStart').style.display='none';
  setMsg('采集完成: '+count+'/'+target+' (姓名: '+pname+')','ok');
}

function tick(){
  if(!running)return;
  ctx.drawImage(video,0,0,640,480);
  requestAnimationFrame(tick);
}

function doCapture(){
  if(!running||count>=target||sending)return;
  sending=true; el('btnSnap').disabled=true;
  setMsg('拍照中...','warn');
  canvas.toBlob(function(blob){
    if(!blob){sending=false;el('btnSnap').disabled=false;return;}
    var fd=new FormData();
    fd.append('name',pname); fd.append('images',blob,'cap.jpg');
    fetch('/register',{method:'POST',body:fd})
      .then(function(r){return r.json();})
      .then(function(data){
        sending=false; el('btnSnap').disabled=false;
        if(data.status==='ok'){
          count++;
          el('barFill').style.width=Math.min(100,Math.round(count/target*100))+'%';
          video.style.borderColor='#4c4';
          setTimeout(function(){video.style.borderColor='#555';},200);
          if(count>=target){setMsg('采集完成! '+count+'/'+target+' ✓','ok');setTimeout(stopAll,600);}
          else{setMsg('OK! 继续拍照 '+count+'/'+target,'ok');}
        }else{
          setMsg('未检测到人脸，请正对摄像头重试 ('+count+'/'+target+')','warn');
          video.style.borderColor='#e44';
          setTimeout(function(){video.style.borderColor='#555';},400);
        }
      }).catch(function(e){sending=false;el('btnSnap').disabled=false;setMsg('网络错误','err');});
  },'image/jpeg',0.85);
}
</script>
</body>
</html>"""

    @app.route("/status", methods=["GET"])
    def status():
        """Health check and server info."""
        assert _database is not None
        return jsonify({
            "status": "ok",
            "identities": _database.list_identities(),
            "database_size": _database.size,
            "threshold": threshold,
            "serial": "mock" if serial_mock else f"{serial_port}@{serial_baudrate}",
        })

    @app.route("/recognize", methods=["POST"])
    def recognize():
        """Recognise faces in an uploaded image.

        Accepts ``multipart/form-data`` with field ``image`` (JPEG/PNG).
        Returns JSON with face results and pushes commands to the MCU.
        """
        global _pipeline, _bridge, _command_builder

        if "image" not in request.files:
            return jsonify({"error": "missing 'image' field"}), 400

        file = request.files["image"]
        raw = file.read()
        if not raw:
            return jsonify({"error": "empty image"}), 400

        # Decode image
        arr = np.frombuffer(raw, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            return jsonify({"error": "cannot decode image"}), 400

        # Run pipeline
        assert _pipeline is not None
        result = _pipeline.process_image(image)

        # Build response
        faces_json = []
        for face in result.faces:
            faces_json.append({
                "bbox": list(face.bbox),
                "identity": face.identity,
                "confidence": float(face.confidence),
                "all_scores": {k: float(v) for k, v in face.all_scores.items()},
            })

        response_data = {
            "elapsed_ms": result.elapsed_ms,
            "face_count": len(result.faces),
            "faces": faces_json,
        }

        # Send command to MCU
        assert _command_builder is not None
        assert _bridge is not None
        commands = _command_builder.build(result)
        _bridge.send_lines(commands)

        return jsonify(response_data)

    @app.route("/register", methods=["POST"])
    def register():
        """Register a face identity from uploaded images.

        Accepts ``multipart/form-data``:
            - ``name`` (string) — identity label
            - ``images`` (one or more files) — face photos

        Detects the first face in each image, computes embeddings,
        and stores them under ``name``.
        """
        global _database, _pipeline, _capture_detector

        name = request.form.get("name", "").strip()
        if not name:
            return jsonify({"error": "missing 'name' field"}), 400

        files = request.files.getlist("images")
        if not files:
            return jsonify({"error": "no images uploaded"}), 400

        assert _pipeline is not None
        assert _database is not None
        assert _capture_detector is not None

        import os, time as _time
        photo_dir = os.path.join("captured_faces", name)
        os.makedirs(photo_dir, exist_ok=True)

        registered = 0
        for file in files:
            raw = file.read()
            if not raw:
                continue
            arr = np.frombuffer(raw, dtype=np.uint8)
            image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if image is None:
                continue

            # Use lenient detector for capture
            aligned = _capture_detector.extract_faces(image)
            if not aligned:
                continue

            emb = _pipeline.recognizer.embed_single(aligned[0])
            _database.add(name, emb)
            registered += 1

            # Save original photo to captured_faces/<name>/
            ts = int(_time.time() * 1000)
            cv2.imwrite(os.path.join(photo_dir, f"{ts}.jpg"), image)

        if registered > 0:
            _database.save()
            return jsonify({
                "status": "ok",
                "identity": name,
                "samples": registered,
                "total_identities": _database.size,
                "identities": _database.list_identities(),
            })
        else:
            return jsonify({"error": "no faces detected in any image"}), 400

    @app.route("/stream")
    def stream():
        """MJPEG video stream with annotated faces.

        Opens the default camera (index 0).  Each frame is run through the
        pipeline, annotated, and streamed as JPEG via HTTP.
        """
        return Response(
            _generate_frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    def _generate_frames():
        """Generator that yields JPEG frames for the MJPEG stream."""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            yield (b"--frame\r\n"
                   b"Content-Type: text/plain\r\n\r\n"
                   b"Cannot open camera\r\n")
            return

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Run pipeline
                assert _pipeline is not None
                result = _pipeline.process_image(frame)

                # Annotate
                annotated = _pipeline.annotate_frame(frame, result)

                # Encode as JPEG
                _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])

                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" +
                       jpeg.tobytes() + b"\r\n")

                # Send commands to MCU
                assert _command_builder is not None
                assert _bridge is not None
                _bridge.send_lines(_command_builder.build(result))

        except GeneratorExit:
            pass
        finally:
            cap.release()

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    @app.teardown_appcontext
    def _shutdown(error=None):
        pass  # serial cleanup is handled separately

    return app
