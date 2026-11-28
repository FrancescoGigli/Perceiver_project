"""Video animati e narrati delle 18 tappe dello Studio guidato.

Esempi (da N:\\Perceiver_project, con il Python di sistema che ha Playwright):

    python -X utf8 strumenti/studio_media/video_guida/genera_video.py --tappa pixel --voce microsoft
    python -X utf8 strumenti/studio_media/video_guida/genera_video.py --tappa 9 --voce kokoro
    python -X utf8 strumenti/studio_media/video_guida/genera_video.py --tappa tutte --voce microsoft
    python -X utf8 strumenti/studio_media/video_guida/genera_video.py --tappa pixel --solo-copione

I testi vengono dai file dello Studio (sito/studio/ripasso-*.js) e non sono
riscritti: cambia solo la pronuncia (pronuncia.py). Ogni frase viene sintetizzata
e misurata; il video è catturato fotogramma per fotogramma con quei tempi.
Uscita fuori dal repository: MP4 H.264/AAC 1920×1080 con sottotitoli, VTT,
SRT e piano JSON compatibile con il player dello Studio.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

QUI = Path(__file__).resolve().parent
REPO = QUI.parents[2]
sys.path.insert(0, str(QUI))
from pronuncia import frasi  # noqa: E402
import risultati  # noqa: E402

RUNTIME = Path(os.environ.get("PERCEIVER_VOICE_ROOT", Path.home() / "PerceiverTutor" / "voice"))
USCITA = Path.home() / "Downloads" / "Perceiver-video" / "guida"
VOCI = {"kokoro": "im_nicola", "microsoft": "it-IT-GiuseppeMultilingualNeural"}
RATE = 24000

# Pause (secondi): danno il tempo di guardare lo schema prima che la voce parta.
LEAD = {"cover": 1.1, "figure": .7, "flow": 1.0, "frame": .9, "code": 1.4, "orale": .7, "question": .7, "outro": .7,
        "bars": 1.6, "table": .6, "list": 1.0}
GAP = .32
TAIL = .75
PAUSA_DOMANDA = 7.0


# ---------------------------------------------------------------- copione
def copione(t: dict) -> list[dict]:
    """Scene della tappa con le unità di narrazione (target, testo mostrato)."""
    scene = []

    def add(kind, chip, data, unita):
        scene.append({"kind": kind, "chip": chip, "data": data, "units": unita})

    intro = frasi(t["intro"])
    add("cover", "", {"index": t["index"], "total": t["total"], "part": t["part"], "title": t["title"], "sentences": intro},
        [{"target": "head", "text": f"Tappa {t['index']}. {t['title']}."}] +
        [{"target": f"s{i}", "text": s} for i, s in enumerate(intro)])

    if t["figureUrl"] and t["caption"]:
        cap = frasi(t["caption"])
        add("figure", "La figura", {"src": t["figureUrl"], "alt": t["alt"], "sentences": cap},
            [{"target": f"s{i}", "text": s} for i, s in enumerate(cap)])

    spieg = frasi(t["explanation"])
    add("flow", "Il ragionamento", {"flow": t["flow"], "sentences": spieg},
        [{"target": f"s{i}", "text": s} for i, s in enumerate(spieg)])

    prev = None
    for k, f in enumerate(t["frames"], 1):
        cap = frasi(f["caption"])
        add("frame", "Passo per passo", {"k": k, "n": len(t["frames"]), "title": f["title"], "sentences": cap,
                                         "nodes": f["nodes"], "edges": f["edges"], "prev": prev},
            [{"target": "title", "text": f["title"] + "."}] + [{"target": f"s{i}", "text": s} for i, s in enumerate(cap)])
        prev = {"nodes": f["nodes"], "edges": f["edges"]}

    codice = t.get("code") or {}
    passi = codice.get("steps") or []
    for k, s in enumerate(passi, 1):
        spieg = frasi(s["explain"])
        add("code", f"Nel codice · {k} di {len(passi)}",
            {"k": k, "n": len(passi), "label": s["label"], "path": s["path"], "start": s["start"], "end": s["end"],
             "code": s["code"], "input": s["input"], "output": s["output"], "sentences": spieg},
            [{"target": "label", "text": s["label"] + "."},
             {"target": "input", "text": "Entra: " + s["input"]}] +
            [{"target": f"s{i}", "text": x} for i, x in enumerate(spieg)] +
            [{"target": "output", "text": "Esce: " + s["output"]}])

    if codice.get("orale"):
        orale = frasi(codice["orale"])
        add("orale", "All’esame", {"sentences": orale},
            [{"target": "head", "text": "Da dire all’esame."}] + [{"target": f"s{i}", "text": s} for i, s in enumerate(orale)])

    if t["question"]:
        q, a = frasi(t["question"]), frasi(t["answer"])
        add("question", "Domanda", {"question": q, "answer": a},
            [{"target": "head", "text": "Domanda d’esame."}] + [{"target": f"q{i}", "text": s} for i, s in enumerate(q)] +
            [{"target": "pause", "text": ""}] +
            [{"target": "ahead", "text": "Risposta."}] + [{"target": f"a{i}", "text": s} for i, s in enumerate(a)])

    nxt = t.get("next")
    add("outro", "", {"index": t["index"], "total": t["total"], "next": nxt},
        [{"target": "next", "text": f"Prossima tappa: {nxt}." if nxt else "Hai completato la guida."}])
    return scene


# ---------------------------------------------------------------- voce
def sintetizza(scene: list[dict], motore: str, voce: str, velocita: float, cache: Path, lavoro: Path) -> dict:
    items, ids = [], {}
    for si, sc in enumerate(scene):
        for ui, u in enumerate(sc["units"]):
            if u["text"]:
                uid = f"{si}.{ui}"
                items.append({"id": uid, "text": u["text"]})
    job = lavoro / f"lavori-{motore}.json"
    res = lavoro / f"risultati-{motore}.json"
    job.write_text(json.dumps({"engine": motore, "voice": voce, "speed": velocita, "cache": str(cache),
                               "runtime": str(RUNTIME), "items": items}, ensure_ascii=False), encoding="utf-8")
    python_voce = RUNTIME / "venv" / "Scripts" / "python.exe"
    subprocess.run([str(python_voce), "-X", "utf8", str(QUI / "voce.py"), str(job), str(res)], check=True)
    for r in json.loads(res.read_text(encoding="utf-8")):
        ids[r["id"]] = r
    return ids


def tempi(scene: list[dict], voci: dict) -> tuple[list[dict], float, list[tuple[float, str]]]:
    """Assegna inizio e fine a scene e frasi a partire dalle durate misurate."""
    t, timeline, clip = 0.0, [], []
    for si, sc in enumerate(scene):
        start = t
        t += LEAD[sc["kind"]]
        cues, pausa = [], None
        for ui, u in enumerate(sc["units"]):
            if u["target"] == "pause":
                pausa = (t - start, t - start + PAUSA_DOMANDA)
                t += PAUSA_DOMANDA + .4
                continue
            v = voci[f"{si}.{ui}"]
            cues.append({"target": u["target"], "start": round(t, 3), "end": round(t + v["duration"], 3),
                         "text": u["text"], "spoken": v["spoken"]})
            clip.append((t, v["wav"]))
            t += v["duration"] + GAP
        t += TAIL - GAP + (1.0 if sc["kind"] == "outro" else 0)
        data = dict(sc["data"])
        if pausa:
            data["pauseStart"], data["pauseEnd"] = round(pausa[0], 3), round(pausa[1], 3)
        timeline.append({"id": f"s{si:02d}-{sc['kind']}", "kind": sc["kind"], "chip": sc["chip"],
                         "start": round(start, 3), "end": round(t, 3), "data": data, "cues": cues})
    return timeline, round(t, 3), clip


def mixa(clip: list[tuple[float, str]], durata: float, uscita: Path):
    """Colloca ogni frase al suo istante: le frasi non si sovrappongono mai."""
    totale = int(round(durata * RATE))
    with wave.open(str(uscita), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        scritti = 0
        for inizio, wav in clip:
            pos = int(round(inizio * RATE))
            if pos > scritti:
                out.writeframes(b"\0\0" * (pos - scritti))
                scritti = pos
            with wave.open(wav, "rb") as w:
                assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, wav
                dati = w.readframes(w.getnframes())
            out.writeframes(dati)
            scritti += len(dati) // 2
        if totale > scritti:
            out.writeframes(b"\0\0" * (totale - scritti))


def ts(sec: float, sep: str) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def sottotitoli(timeline: list[dict], base: Path):
    cues = [c for sc in timeline for c in sc["cues"] if c["text"]]
    vtt = ["WEBVTT", ""]
    srt = []
    for i, c in enumerate(cues, 1):
        vtt += [f"{ts(c['start'], '.')} --> {ts(c['end'], '.')}", c["text"], ""]
        srt += [str(i), f"{ts(c['start'], ',')} --> {ts(c['end'], ',')}", c["text"], ""]
    base.with_suffix(".vtt").write_text("\n".join(vtt), encoding="utf-8")
    base.with_suffix(".srt").write_text("\n".join(srt), encoding="utf-8")


def piano(t: dict, timeline: list[dict], durata: float, motore: str, voce: str, uscita: Path):
    scene = []
    for sc in timeline:
        testo = " ".join(c["text"] for c in sc["cues"] if c["text"]) or sc["data"].get("title", "")
        item = {"id": sc["id"], "kind": sc["kind"], "title": sc["chip"] or t["title"], "text": testo,
                "start": sc["start"], "end": sc["end"]}
        if sc["kind"] == "code":
            item["code"] = sc["data"]["code"]
            item["source"] = f"{sc['data']['path']}:{sc['data']['start']}-{sc['data']['end']}"
        scene.append(item)
    uscita.write_text(json.dumps({
        "mediaGenerated": True, "timingsVerified": True, "kind": "guida-tappa",
        "tappa": t["index"], "slug": t["slug"], "title": t["title"], "part": t["part"],
        "chapter": t["chapter"], "voiceEngine": motore, "voice": voce, "duration": durata,
        "source": "sito/studio/ripasso-basi.js, ripasso-tappe.js, ripasso-scene.js, ripasso-codice.js",
        "scenes": scene}, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- cattura
class Silenzioso(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def server():
    handler = functools.partial(Silenzioso, directory=str(REPO))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def apri_palco(pw, porta: int):
    browser = pw.chromium.launch(args=["--force-color-profile=srgb", "--font-render-hinting=none"])
    page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1.5, reduced_motion="no-preference")
    errori = []
    page.on("pageerror", lambda e: errori.append(str(e)))
    page.goto(f"http://127.0.0.1:{porta}/strumenti/studio_media/video_guida/stage.html")
    page.wait_for_function("window.stage && window.perceiverRipasso")
    return browser, page, errori


def cattura(page, timeline: dict, audio: Path, srt: Path, mp4: Path, fps: int, anteprime: list[float] | None, cartella: Path):
    page.evaluate("tl => stage.load(tl)", timeline)
    if anteprime:
        for x in anteprime:
            page.evaluate("t => stage.seek(t)", x)
            page.screenshot(path=str(cartella / f"anteprima-{x:07.2f}.png"))
        return
    n = int(timeline["duration"] * fps)
    # Prima video e audio; i sottotitoli si aggiungono dopo, senza ricodifica,
    # così FFmpeg non trattiene in memoria i fotogrammi in attesa delle frasi.
    grezzo = cartella / "video-audio.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg", "-i", "-",
           "-i", str(audio), "-map", "0:v", "-map", "1:a",
           # I JPEG del browser sono a gamma piena: si converte alla gamma video standard.
           "-vf", "scale=in_range=full:out_range=tv,format=yuv420p", "-color_range", "tv",
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-tune", "animation", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-shortest", str(grezzo)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(n):
        page.evaluate("t => stage.seek(t)", i / fps)
        ff.stdin.write(page.screenshot(type="jpeg", quality=93))
        if i and i % (fps * 30) == 0:
            fatto = i / n
            print(f"  fotogrammi {i}/{n} ({fatto:.0%}), restano circa {int((time.time() - t0) / fatto * (1 - fatto))} s", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("FFmpeg ha restituito un errore")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(grezzo), "-i", str(srt),
                    "-map", "0:v", "-map", "0:a", "-map", "1:s", "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text",
                    "-metadata:s:a:0", "language=ita", "-metadata:s:s:0", "language=ita",
                    "-movflags", "+faststart", str(mp4)], check=True)
    grezzo.unlink()
    print(f"  cattura: {n} fotogrammi in {int(time.time() - t0)} s", flush=True)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tappa", required=True, help="slug (es. pixel), numero 1-18 oppure 'tutte'")
    ap.add_argument("--voce", choices=sorted(VOCI), default="microsoft")
    ap.add_argument("--nome-voce", help="voce specifica del motore (default: %s)" % VOCI)
    ap.add_argument("--velocita", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--uscita", type=Path, default=USCITA)
    ap.add_argument("--solo-copione", action="store_true", help="stampa le scene e le frasi, senza voce né video")
    ap.add_argument("--anteprima", help="istanti in secondi separati da virgole: salva PNG invece del video")
    ap.add_argument("--sovrascrivi", action="store_true")
    a = ap.parse_args()

    uscita = a.uscita.resolve()
    if REPO in uscita.parents or uscita == REPO:
        raise SystemExit("La cartella di uscita deve stare fuori dal repository.")
    voce = a.nome_voce or VOCI[a.voce]
    from playwright.sync_api import sync_playwright

    srv = server()
    try:
        with sync_playwright() as pw:
            browser, page, errori = apri_palco(pw, srv.server_address[1])
            tappe = page.evaluate("stage.source()")
            for i, t in enumerate(tappe):
                t["next"] = tappe[i + 1]["title"] if i + 1 < len(tappe) else risultati.TITOLO
            lavori = [(t, lambda t=t: copione(t)) for t in tappe]
            meta_r = {"index": 19, "slug": risultati.SLUG, "title": risultati.TITOLO}
            lavori.append((meta_r, lambda: risultati.copione_risultati(REPO)))
            if a.tappa != "tutte":
                lavori = [(t, f) for t, f in lavori if a.tappa in (t["slug"], str(t["index"]))]
                if not lavori:
                    raise SystemExit("Tappa sconosciuta. Disponibili: " + ", ".join(
                        f"{t['index']}={t['slug']}" for t in tappe) + f", 19={risultati.SLUG}")
            for t, fare in lavori:
                scene = fare()
                if isinstance(scene, tuple):
                    t, scene = scene
                if a.solo_copione:
                    for sc in scene:
                        print(f"\n[{sc['kind']}] {sc['chip']}")
                        for u in sc["units"]:
                            print(f"  {u['target']:>7}: {u['text']}")
                    continue
                nome = f"guida-{t['index']:02d}-{t['slug']}-{a.voce}"
                cartella = uscita / nome
                mp4 = uscita / f"{nome}.mp4"
                if mp4.exists() and not a.sovrascrivi and not a.anteprima:
                    print(f"{mp4.name} esiste già: salto (usa --sovrascrivi).")
                    continue
                cartella.mkdir(parents=True, exist_ok=True)
                print(f"\n== Video {t['index']}: {t['title']} ({a.voce}, {voce})", flush=True)
                voci = sintetizza(scene, a.voce, voce, a.velocita, uscita / f"cache-{a.voce}", cartella)
                linea, durata, clip = tempi(scene, voci)
                timeline = {"meta": {k: t.get(k) for k in ("index", "total", "part", "title", "slug", "kicker")},
                            "duration": durata, "scenes": linea}
                base = uscita / nome
                audio = cartella / "voce.wav"
                mixa(clip, durata, audio)
                sottotitoli(linea, base)
                anteprime = [float(x) for x in a.anteprima.split(",")] if a.anteprima else None
                print(f"  durata {durata:.1f} s, {len(linea)} scene; cattura a {a.fps} fps…", flush=True)
                cattura(page, timeline, audio, base.with_suffix(".srt"), mp4, a.fps, anteprime, cartella)
                if errori:
                    raise SystemExit("Errori nella pagina: " + "; ".join(errori[:3]))
                if not anteprime:
                    piano(t, linea, durata, a.voce, voce, uscita / f"{nome}-piano.json")
                    (cartella / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False), encoding="utf-8")
                    print(f"  pronto: {mp4}", flush=True)
            browser.close()
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
