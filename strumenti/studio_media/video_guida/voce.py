"""Sintesi delle frasi della guida. Gira nell'ambiente voce esterno al repository.

Uso: python voce.py lavori.json risultati.json
Il file dei lavori contiene motore, voce, velocità, cartella cache ed elenco
{id, text}. Ogni frase diventa un WAV mono 24 kHz a 16 bit, riusato dalla cache
se testo, motore e voce non cambiano.

Motori:
- kokoro: rete neurale locale (Kokoro 82M). I tratti italiani passano da eSpeak
  in italiano, i termini tecnici inglesi da eSpeak in inglese americano.
- microsoft: voci neurali Microsoft tramite edge-tts. Il testo viene inviato al
  servizio di sintesi di Microsoft. Si usa una voce solo italiana (Diego): la
  Multilingual (Giuseppe) sceglie la lingua frase per frase e sulle frasi brevi
  passa a inglese, spagnolo o francese («Tappa 12.», «Campiona la superficie.»),
  e il servizio rifiuta il tag SSML <lang> che servirebbe a imporre l'italiano.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pronuncia import normalizza, segmenti  # noqa: E402

RATE = 24000


def chiave(lavoro: dict, parlato: str) -> str:
    base = json.dumps([lavoro["engine"], lavoro["voice"], lavoro.get("speed", 1.0), parlato], ensure_ascii=False)
    return hashlib.sha1(base.encode("utf-8")).hexdigest()[:20]


def durata(percorso: Path) -> float:
    with wave.open(str(percorso), "rb") as w:
        return w.getnframes() / w.getframerate()


class Kokoro:
    def __init__(self, runtime: Path):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro as Modello
        from misaki.espeak import EspeakG2P
        opzioni = ort.SessionOptions()
        opzioni.intra_op_num_threads = 6
        sessione = ort.InferenceSession(str(runtime / "kokoro-v1.0.onnx"), sess_options=opzioni,
                                        providers=["CPUExecutionProvider"])
        self.modello = Modello.from_session(sessione, str(runtime / "voices-v1.0.bin"))
        self.g2p = {"it": EspeakG2P(language="it"), "en": EspeakG2P(language="en-us")}

    # Con la voce italiana di Kokoro, «Perceiver» in fonemi inglesi suona «Pursive»:
    # si scrive come lo pronuncia uno studente italiano.
    PAROLE = {"Perceiver": "Persìver", "perceiver": "persìver"}

    def fonemi(self, testo: str) -> str:
        parti = []
        for originale, parlato in self.PAROLE.items():
            testo = testo.replace(originale, parlato)
        for lingua, pezzo in segmenti(testo):
            fon, _ = self.g2p[lingua](pezzo)
            if fon.strip():
                parti.append(fon.strip())
        return " ".join(parti)

    def pezzi(self, testo: str) -> list[str]:
        # Kokoro accetta al massimo circa 500 fonemi: si spezza alle virgole.
        uscita, corrente = [], ""
        for parola in testo.split():
            if len(corrente) + len(parola) > 220 and corrente.rstrip()[-1:] in ",;:":
                uscita.append(corrente.strip())
                corrente = ""
            corrente += " " + parola
        if corrente.strip():
            uscita.append(corrente.strip())
        return uscita

    def sintetizza(self, testo: str, voce: str, velocita: float, uscita: Path):
        import numpy as np
        import soundfile as sf
        audio = []
        for pezzo in self.pezzi(testo):
            campioni, rate = self.modello.create(self.fonemi(pezzo), voce, speed=velocita, is_phonemes=True)
            assert rate == RATE, rate
            audio.append(campioni)
            audio.append(np.zeros(int(RATE * .08), dtype=np.float32))
        sf.write(str(uscita), np.concatenate(audio[:-1]), RATE, subtype="PCM_16")


async def microsoft(lavori: list[tuple[str, Path]], voce: str, velocita: float):
    import edge_tts
    # Il servizio a volte non restituisce audio (limite di frequenza): si riprova
    # con attese crescenti, poche richieste alla volta.
    limite = asyncio.Semaphore(2)
    rate = f"{round((velocita - 1) * 100):+d}%"
    attese = [2, 4, 8, 15, 25, 40, 60]

    async def uno(testo: str, uscita: Path):
        async with limite:
            mp3 = uscita.with_suffix(".mp3")
            for tentativo in range(len(attese) + 1):
                try:
                    await edge_tts.Communicate(testo, voce, rate=rate).save(str(mp3))
                    if mp3.stat().st_size > 0:
                        break
                except Exception as errore:
                    if tentativo == len(attese):
                        raise RuntimeError(f"Nessun audio dopo {tentativo + 1} tentativi: {testo[:80]}") from errore
                await asyncio.sleep(attese[min(tentativo, len(attese) - 1)])
            await asyncio.sleep(.4)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp3), "-ac", "1", "-ar", str(RATE),
                            "-af", "silenceremove=start_periods=1:start_threshold=-50dB,areverse,"
                                   "silenceremove=start_periods=1:start_threshold=-50dB,areverse",
                            "-c:a", "pcm_s16le", str(uscita)], check=True)
            mp3.unlink(missing_ok=True)

    await asyncio.gather(*(uno(t, p) for t, p in lavori))


def main():
    lavoro = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cache = Path(lavoro["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    risultati, mancanti = [], []
    for item in lavoro["items"]:
        parlato = normalizza(item["text"])
        wav = cache / f"{chiave(lavoro, parlato)}.wav"
        risultati.append({"id": item["id"], "spoken": parlato, "wav": str(wav)})
        if not wav.exists():
            mancanti.append((parlato, wav))
    if mancanti:
        print(f"Sintesi di {len(mancanti)} frasi con {lavoro['engine']} ({lavoro['voice']})…", flush=True)
    if lavoro["engine"] == "kokoro" and mancanti:
        motore = Kokoro(Path(lavoro["runtime"]))
        for i, (testo, wav) in enumerate(mancanti, 1):
            motore.sintetizza(testo, lavoro["voice"], float(lavoro.get("speed", 1.0)), wav)
            if i % 10 == 0:
                print(f"  {i}/{len(mancanti)}", flush=True)
    elif lavoro["engine"] == "microsoft" and mancanti:
        asyncio.run(microsoft(mancanti, lavoro["voice"], float(lavoro.get("speed", 1.0))))
    for r in risultati:
        r["duration"] = durata(Path(r["wav"]))
    Path(sys.argv[2]).write_text(json.dumps(risultati, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
