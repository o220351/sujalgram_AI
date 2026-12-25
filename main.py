from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi import Request
import sqlite3
import random
from fastapi.staticfiles import StaticFiles
import os
import numpy as np
import cv2
from scipy.fft import rfft, rfftfreq
from sklearn.ensemble import IsolationForest
import random
from datetime import datetime
import json
import time
try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

app = FastAPI(title="Smart Sujal Gram - Unified Rural Water & Waste AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def serve_frontend():
    return FileResponse("index.html")

normal_data = np.random.normal(loc=[12.0, 2.5, 0.3, 1.2], scale=[1.5, 0.2, 0.08, 0.3], size=(200, 4))
anomaly_model = IsolationForest(contamination=0.08, random_state=42)
anomaly_model.fit(normal_data)


# =====================================================================
#  LIVE HARDWARE NODES (ESP32 / Wokwi) over MQTT
# =====================================================================
MQTT_HOST = "broker.hivemq.com"
MQTT_PORT = 1883
MQTT_TOPIC = "jalrakshak/gp001/#"
NODE_ONLINE_SECONDS = 60

LIVE = {"household": None, "pipeline": None, "mlp": None}
MQTT_STATE = {"connected": False, "error": None, "count": 0, "last_topic": None, "last_at": None}

# ML for live data (trained on synthetic "normal" readings)
_rng = np.random.default_rng(7)
hh_normal = np.column_stack([
    _rng.normal(10, 2.5, 400),          # flow_in  (L/min)
    np.abs(_rng.normal(0.5, 0.5, 400)), # loss = flow_in - flow_out
    _rng.normal(0.5, 0.2, 400),         # frc ppm
    _rng.normal(250, 100, 400),         # tds ppm
    np.abs(_rng.normal(1.5, 0.8, 400)), # turbidity NTU
])
hh_model = IsolationForest(contamination=0.05, random_state=42).fit(hh_normal)

pipe_normal = np.column_stack([
    np.abs(_rng.normal(3, 3, 400)),     # loss %
    _rng.normal(3, 0.4, 400),           # pressure bar
    np.abs(_rng.normal(15, 8, 400)),    # vibration index
])
pipe_model = IsolationForest(contamination=0.05, random_state=42).fit(pipe_normal)


def _ai(model, row):
    x = np.array([row], dtype=float)
    return {
        "ai_anomaly": bool(model.predict(x)[0] == -1),
        "ai_score": round(float(model.decision_function(x)[0]), 3),
    }


def enrich(kind, p):
    """Add ML results to a node payload."""
    p = dict(p)
    if kind == "household":
        loss = max(float(p.get("flow_in", 0)) - float(p.get("flow_out", 0)), 0)
        p.update(_ai(hh_model, [p.get("flow_in", 0), loss, p.get("frc_ppm", 0),
                                p.get("tds", 0), p.get("turbidity", 0)]))
    elif kind == "pipeline":
        p.update(_ai(pipe_model, [p.get("loss_pct", 0), p.get("pressure_bar", 0),
                                  p.get("vibration", 0)]))
        # failure prediction: how long until the 15 % leak limit at the current trend
        loss, trend = float(p.get("loss_pct", 0)), float(p.get("loss_trend", 0))
        if trend > 0.1 and loss < 15 and not p.get("leak") and not p.get("burst"):
            p["predicted_leak_in_s"] = int(((15 - loss) / trend) * 2)  # node samples every 2 s
        else:
            p["predicted_leak_in_s"] = None
    return p


def _kind_from_topic(topic):
    if topic.endswith("fhtc0001") or "/fhtc" in topic:
        return "household"
    if topic.endswith("pipeline01") or "/pipeline" in topic:
        return "pipeline"
    if topic.endswith("/mlp"):
        return "mlp"
    return None


def process_message(topic, payload_bytes):
    kind = _kind_from_topic(topic)
    if not kind:
        return
    try:
        data = json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        return
    # MLP node also sends heartbeats; keep every message (latest wins)
    LIVE[kind] = {"data": enrich(kind, data), "received_at": time.time(), "topic": topic}
    try:
        _auto_from_sensor(kind, LIVE[kind]["data"])
    except Exception:
        pass


def _on_connect(client, userdata, *args):
    MQTT_STATE["connected"] = True
    MQTT_STATE["error"] = None
    client.subscribe(MQTT_TOPIC)


def _on_disconnect(client, userdata, *args):
    MQTT_STATE["connected"] = False


def _on_message(client, userdata, msg):
    MQTT_STATE["count"] += 1
    MQTT_STATE["last_topic"] = msg.topic
    MQTT_STATE["last_at"] = time.time()
    process_message(msg.topic, msg.payload)


def start_mqtt():
    if mqtt is None:
        MQTT_STATE["error"] = "paho-mqtt not installed (run: pip install paho-mqtt)"
        return
    try:
        try:   # paho-mqtt 2.x
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, client_id="sujal-gram-dash-%d" % random.randint(1000, 9999))
        except AttributeError:  # paho-mqtt 1.x
            client = mqtt.Client(client_id="sujal-gram-dash-%d" % random.randint(1000, 9999))
        client.on_connect = _on_connect
        client.on_disconnect = _on_disconnect
        client.on_message = _on_message
        client.connect_async(MQTT_HOST, MQTT_PORT, keepalive=60)
        client.loop_start()
    except Exception as e:
        MQTT_STATE["error"] = str(e)


@app.on_event("startup")
def _startup():
    start_mqtt()


@app.get("/api/nodes/live")
def live_nodes():
    now = time.time()
    out = {}
    for kind, item in LIVE.items():
        if item is None:
            out[kind] = {"online": False, "age_s": None, "data": None}
        else:
            age = round(now - item["received_at"], 1)
            out[kind] = {"online": age < NODE_ONLINE_SECONDS, "age_s": age, "data": item["data"]}
    la = MQTT_STATE["last_at"]
    return {"mqtt": {"broker": MQTT_HOST, "topic": MQTT_TOPIC, **MQTT_STATE,
                     "last_age_s": round(now - la, 1) if la else None}, "nodes": out}



# ---------- 3D village page ----------
os.makedirs("assets", exist_ok=True)
app.mount("/assets", StaticFiles(directory="assets"), name="assets")

@app.get("/village")
def serve_village():
    return FileResponse("village.html")

@app.get("/api/village-model")
def village_model():
    for name in ("village.glb", "village.gltf", "village.obj"):
        if os.path.exists(os.path.join("assets", name)):
            return {"file": name}
    return {"file": None}


# =====================================================================
#  JALSETU: complaints, plumbers, work proof, villager confirmation
# =====================================================================
DB_FILE = "jalsetu.db"
ESCALATE_BLOCK_H = 24      # hours unresolved -> Block officer   (edit to 0.02 to demo in ~1 minute)
ESCALATE_DISTRICT_H = 72   # hours unresolved -> District officer (edit to 0.05 to demo)
AUTO_CLOSE_READINGS = 5    # sensor complaints close after this many normal readings in a row

def q(sql, args=(), commit=False):
    c = sqlite3.connect(DB_FILE)
    c.row_factory = sqlite3.Row
    try:
        cur = c.execute(sql, args)
        rows = cur.fetchall()
        if commit:
            c.commit()
        return rows, cur.lastrowid
    finally:
        c.close()

q("""CREATE TABLE IF NOT EXISTS tickets(id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL, village TEXT,
   house_id TEXT, category TEXT, description TEXT, phone TEXT, pin TEXT, status TEXT, source TEXT,
   plumber_id INTEGER, plumber_name TEXT, work_note TEXT, work_photo TEXT, work_at REAL,
   resolved_at REAL, reopened INTEGER DEFAULT 0, villager_comment TEXT)""", commit=True)
q("""CREATE TABLE IF NOT EXISTS plumbers(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT,
   phone TEXT UNIQUE, village TEXT, approved INTEGER DEFAULT 0)""", commit=True)


def _level(d, h):
    if d["status"] == "resolved":
        return None
    rep = d.get("reopened") or 0
    if h >= ESCALATE_DISTRICT_H or rep >= 3:
        return "District officer"
    if h >= ESCALATE_BLOCK_H or rep >= 2:
        return "Block officer"
    return "Gram Panchayat"


def _t(r, photo=False):
    d = dict(r)
    d.pop("pin", None)
    d["has_photo"] = bool(d.get("work_photo"))
    if not photo:
        d.pop("work_photo", None)
    end = d.get("resolved_at") or time.time()
    raw = (end - d["created"]) / 3600
    d["age_h"] = round(raw, 2)
    d["escalation"] = _level(d, raw)
    return d


def new_ticket(village, house_id, category, description, phone, source="villager"):
    pin = "%04d" % random.randint(0, 9999)
    _, tid = q("INSERT INTO tickets(created,village,house_id,category,description,phone,pin,status,source) "
               "VALUES(?,?,?,?,?,?,?,?,?)",
               (time.time(), village, house_id, category, description, phone, pin, "open", source), commit=True)
    return tid, pin


def auto_ticket(category, house_id, description):
    rows, _ = q("SELECT id FROM tickets WHERE source='sensor' AND category=? AND house_id=? AND status!='resolved'",
                (category, house_id))
    if not rows:
        new_ticket("Sujal Gram", house_id, category, description, "", "sensor")


NORMAL_STREAK = {}


def _close_if_normal(category, house_id, bad):
    """A sensor complaint closes only when the readings stay normal. No manual close."""
    key = (category, house_id)
    if bad:
        NORMAL_STREAK[key] = 0
        return
    NORMAL_STREAK[key] = NORMAL_STREAK.get(key, 0) + 1
    if NORMAL_STREAK[key] >= AUTO_CLOSE_READINGS:
        q("UPDATE tickets SET status='resolved', resolved_at=?, villager_comment='Auto-closed: sensor readings back to normal' "
          "WHERE source='sensor' AND category=? AND house_id=? AND status!='resolved'",
          (time.time(), category, house_id), commit=True)


def _auto_from_sensor(kind, d):
    if kind == "pipeline":
        pid = d.get("pipe_id", "pipeline")
        bad = bool(d.get("leak") or d.get("burst"))
        if bad:
            auto_ticket("Pipeline leak", pid, "Sensor alert: %s, loss %s%%" % (d.get("status"), d.get("loss_pct")))
        _close_if_normal("Pipeline leak", pid, bad)
    if kind == "household":
        hid = d.get("fhtc_id", "tap")
        lc, cf = bool(d.get("low_chlorine")), bool(d.get("contaminant_flag"))
        if lc:
            auto_ticket("Low chlorine", hid, "Chlorine %s ppm (below 0.2)" % d.get("frc_ppm"))
        _close_if_normal("Low chlorine", hid, lc)
        if cf:
            auto_ticket("Lab test needed", hid, "TDS %s, turbidity %s" % (d.get("tds"), d.get("turbidity")))
        _close_if_normal("Lab test needed", hid, cf)


def _plumber_ok(pid):
    rows, _ = q("SELECT * FROM plumbers WHERE id=? AND approved=1", (pid,))
    return rows[0] if rows else None


@app.get("/help")
def serve_help():
    return FileResponse("help.html")


@app.post("/api/tickets")
async def api_new_ticket(request: Request):
    b = await request.json()
    if not b.get("category"):
        return {"error": "Choose a problem type"}
    tid, pin = new_ticket((b.get("village") or "").strip()[:60], (b.get("house_id") or "").strip()[:40],
                          str(b["category"])[:40], (b.get("description") or "").strip()[:500],
                          (b.get("phone") or "").strip()[:15])
    return {"id": tid, "pin": pin}


@app.get("/api/tickets")
def api_list_tickets():
    rows, _ = q("SELECT * FROM tickets ORDER BY id DESC LIMIT 200")
    items = [_t(r) for r in rows]
    return {"unresolved": sum(1 for i in items if i["status"] != "resolved"), "tickets": items}


@app.get("/api/tickets/{tid}")
def api_ticket(tid: int, pin: str = ""):
    rows, _ = q("SELECT * FROM tickets WHERE id=?", (tid,))
    if not rows or rows[0]["pin"] != pin:
        return {"error": "Wrong ticket ID or PIN"}
    return _t(rows[0], photo=True)


@app.get("/api/tickets/{tid}/photo")
def api_ticket_photo(tid: int):
    rows, _ = q("SELECT work_photo FROM tickets WHERE id=?", (tid,))
    p = rows[0]["work_photo"] if rows else None
    if not p:
        return HTMLResponse("No photo")
    return HTMLResponse('<body style="margin:0;background:#000"><img src="%s" style="max-width:100%%"></body>' % p)


@app.post("/api/tickets/{tid}/accept")
async def api_accept(tid: int, request: Request):
    b = await request.json()
    p = _plumber_ok(b.get("plumber_id"))
    if not p:
        return {"error": "Plumber not approved"}
    q("UPDATE tickets SET status='assigned', plumber_id=?, plumber_name=? WHERE id=? AND status='open'",
      (p["id"], p["name"], tid), commit=True)
    return {"ok": True}


@app.post("/api/tickets/{tid}/work")
async def api_work(tid: int, request: Request):
    b = await request.json()
    p = _plumber_ok(b.get("plumber_id"))
    note = (b.get("note") or "").strip()[:500]
    photo = b.get("photo") or ""
    if not p or not note:
        return {"error": "Write what work was done"}
    if photo and (not photo.startswith("data:image/") or '"' in photo or len(photo) > 1500000):
        photo = ""
    q("UPDATE tickets SET status='work_done', work_note=?, work_photo=?, work_at=? "
      "WHERE id=? AND plumber_id=? AND status='assigned'", (note, photo, time.time(), tid, p["id"]), commit=True)
    return {"ok": True}


@app.post("/api/tickets/{tid}/confirm")
async def api_confirm(tid: int, request: Request):
    b = await request.json()
    rows, _ = q("SELECT * FROM tickets WHERE id=?", (tid,))
    if not rows or rows[0]["pin"] != str(b.get("pin")):
        return {"error": "Wrong ticket ID or PIN"}
    if rows[0]["status"] != "work_done":
        return {"error": "The plumber has not posted finished work yet"}
    if b.get("fixed"):
        q("UPDATE tickets SET status='resolved', resolved_at=? WHERE id=?", (time.time(), tid), commit=True)
    else:
        q("UPDATE tickets SET status='assigned', reopened=reopened+1, villager_comment=? WHERE id=?",
          ((b.get("comment") or "")[:300], tid), commit=True)
    return {"ok": True}


@app.post("/api/tickets/{tid}/official-resolve")
def api_official(tid: int):
    return {"error": "Not allowed. Villager complaints close only when the villager confirms; sensor complaints close only when readings return to normal."}


@app.post("/api/plumbers")
async def api_plumber_register(request: Request):
    b = await request.json()
    name, phone = (b.get("name") or "").strip()[:60], (b.get("phone") or "").strip()[:15]
    if not name or not phone:
        return {"error": "Name and phone are needed"}
    rows, _ = q("SELECT id FROM plumbers WHERE phone=?", (phone,))
    if rows:
        return {"error": "This phone is already registered"}
    q("INSERT INTO plumbers(name,phone,village) VALUES(?,?,?)", (name, phone, (b.get("village") or "")[:60]), commit=True)
    return {"ok": True, "message": "Registered. Wait for Panchayat approval."}


@app.get("/api/plumbers")
def api_plumbers():
    rows, _ = q("SELECT * FROM plumbers ORDER BY id DESC")
    return {"plumbers": [dict(r) for r in rows]}


@app.post("/api/plumbers/login")
async def api_plumber_login(request: Request):
    b = await request.json()
    rows, _ = q("SELECT * FROM plumbers WHERE phone=?", ((b.get("phone") or "").strip(),))
    if not rows:
        return {"error": "Phone not registered"}
    if not rows[0]["approved"]:
        return {"error": "Waiting for Panchayat approval"}
    return {"plumber": dict(rows[0])}


@app.post("/api/plumbers/{pid}/approve")
def api_plumber_approve(pid: int):
    q("UPDATE plumbers SET approved=1 WHERE id=?", (pid,), commit=True)
    return {"ok": True}


q("""CREATE TABLE IF NOT EXISTS houses(id INTEGER PRIMARY KEY AUTOINCREMENT, house_id TEXT UNIQUE,
   village TEXT, mode TEXT)""", commit=True)   # mode: sensor | qr | none
if not q("SELECT id FROM houses")[0]:
    for _i in range(1, 11):
        q("INSERT INTO houses(house_id,village,mode) VALUES(?,?,?)",
          ("FHTC-MH-%04d" % _i, "Sujal Gram", "sensor" if _i == 1 else ("qr" if _i <= 7 else "none")), commit=True)


@app.get("/api/fhtc/live-stream")
def get_village_telemetry(simulate_crisis: bool = False):
    """Registered houses only. No random data: live sensor, QR-only, or not connected."""
    now = time.time()
    node = LIVE.get("household")
    node_on = bool(node and now - node["received_at"] < NODE_ONLINE_SECONDS)
    pn = LIVE.get("pipeline")
    pipe_on = bool(pn and now - pn["received_at"] < NODE_ONLINE_SECONDS)
    open_rows, _ = q("SELECT house_id, category FROM tickets WHERE status!='resolved' AND house_id!=''")
    open_by_house = {}
    for r in open_rows:
        open_by_house.setdefault(r["house_id"].upper(), r["category"])

    out = []
    rows, _ = q("SELECT * FROM houses ORDER BY id")
    for h in rows:
        hid = h["house_id"]
        item = {"fhtc_id": hid, "flow_lpm": "-", "pressure_bar": "-", "frc_ppm": "-", "turbidity_ntu": "-"}
        if h["mode"] == "sensor":
            d = node["data"] if node_on and str(node["data"].get("fhtc_id", "")).upper() == hid.upper() else None
            if d:
                status = "NORMAL"
                if d.get("no_supply"):
                    status = "CRITICAL: No Water Supply"
                elif d.get("leak"):
                    status = "CRITICAL: Pipe Leak / Pressure Drop"
                elif d.get("low_chlorine"):
                    status = "CRITICAL: Water Contamination (Low FRC)"
                elif d.get("contaminant_flag"):
                    status = "CRITICAL: Send for lab test (PFAS / microplastic?)"
                item.update({
                    "fhtc_id": "%s (LIVE ESP32)" % hid,
                    "flow_lpm": d.get("flow_in"),
                    "pressure_bar": pn["data"].get("pressure_bar") if pipe_on else "-",
                    "frc_ppm": d.get("frc_ppm"),
                    "turbidity_ntu": d.get("turbidity"),
                    "status": status,
                })
            else:
                item["status"] = "NO DATA: sensor node offline"
        elif h["mode"] == "qr":
            item["status"] = "NO SENSOR: QR reports only"
        else:
            item["status"] = "NOT CONNECTED"
        c = open_by_house.get(hid.upper())
        if c and not item["status"].startswith("CRITICAL"):
            item["status"] = "CRITICAL: Complaint open (%s)" % c
        out.append(item)

    imis_sync_payload = {
        "sujal_gaon_id": "SG-AP-2026-0942",
        "gram_panchayat": "Shermahammadpuram",
        "sync_timestamp": datetime.utcnow().isoformat(),
        "total_fhtc_monitored": len(out),
        "functional_taps": sum(1 for x in out if x["status"] == "NORMAL" or x["status"].startswith("NO SENSOR")),
        "houses_with_live_sensor": sum(1 for h in rows if h["mode"] == "sensor"),
        "houses_qr_only": sum(1 for h in rows if h["mode"] == "qr"),
        "houses_not_connected": sum(1 for h in rows if h["mode"] == "none"),
        "water_quality_compliance": "ALERT_TRIGGERED" if any(x["status"].startswith("CRITICAL") for x in out) else "COMPLIANT",
    }
    return {"telemetry": out, "imis_sync": imis_sync_payload}

@app.post("/api/vision/analyze-frc-strip")
async def analyze_frc_strip(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    h, w, _ = img.shape
    pad = img[int(h*0.4):int(h*0.6), int(w*0.4):int(w*0.6)]
    hsv = cv2.cvtColor(pad, cv2.COLOR_BGR2HSV)
    mean_saturation = float(np.mean(hsv[:, :, 1]))

    estimated_ppm = round(min(max((mean_saturation - 20) / 180.0, 0.0), 1.0), 2)
    status = "SAFE (0.2 - 0.5 ppm)" if 0.2 <= estimated_ppm <= 0.5 else (
        "LOW CHLORINE (< 0.2 ppm) - Risk of Microbial Contamination" if estimated_ppm < 0.2 else "HIGH CHLORINE (> 0.5 ppm)"
    )

    return {
        "detected_frc_ppm": estimated_ppm,
        "sensitivity_threshold": "0.1 ppm",
        "health_advisory": status
    }

@app.post("/api/vision/count-microplastics")
async def count_microplastics(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 180, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_particles = [c for c in contours if 5 < cv2.contourArea(c) < 2000]

    particle_count = len(valid_particles)
    risk_level = "LOW" if particle_count < 15 else ("MODERATE" if particle_count < 40 else "HIGH CONTAMINATION")

    return {
        "microplastic_particles_detected": particle_count,
        "estimated_concentration_per_liter": particle_count * 10,
        "contamination_risk": risk_level
    }

@app.get("/api/acoustic/detect-leak")
def simulate_acoustic_fft(inject_leak_frequency: bool = False):
    pn = LIVE.get("pipeline")
    if pn and time.time() - pn["received_at"] < NODE_ONLINE_SECONDS:
        d = pn["data"]
        leak = bool(d.get("leak") or d.get("burst"))
        return {
            "leak_detected": leak,
            "dominant_leak_band_energy": d.get("vibration"),
            "estimated_leak_location": "%s (loss %s%%, LIVE ESP32)" % (d.get("pipe_id"), d.get("loss_pct")) if leak else "N/A",
        }
    sample_rate = 4000
    t = np.linspace(0, 1, sample_rate, endpoint=False)
    signal = 0.5 * np.sin(2 * np.pi * 60 * t) + np.random.normal(0, 0.2, sample_rate)
    if inject_leak_frequency:
        signal += 0.9 * np.sin(2 * np.pi * 980 * t)

    yf = np.abs(rfft(signal))
    xf = rfftfreq(sample_rate, 1 / sample_rate)
    leak_band_energy = float(np.mean(yf[(xf >= 800) & (xf <= 1300)]))
    leak_detected = leak_band_energy > 120.0

    return {
        "leak_detected": leak_detected,
        "dominant_leak_band_energy": round(leak_band_energy, 2),
        "estimated_leak_location": "Pipe Node B-4 (142 meters from Overhead Tank)" if leak_detected else "N/A"
    }

@app.post("/api/pwmu/log-mlp-waste")
def calculate_mlp_epr(mlp_weight_kg: float = Form(...)):
    paver_blocks_produced = int(mlp_weight_kg / 1.5)
    epr_revenue_inr = round(mlp_weight_kg * 8.5, 2)
    return {
        "mlp_processed_kg": mlp_weight_kg,
        "paver_blocks_output": paver_blocks_produced,
        "estimated_epr_revenue_inr": epr_revenue_inr,
        "circular_impact": f"Funds {int(epr_revenue_inr / 150)} water quality field test kits for the village!"
    }