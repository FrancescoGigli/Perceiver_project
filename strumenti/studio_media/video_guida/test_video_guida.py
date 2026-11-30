"""Test senza voce né video: pronuncia, frasi, copione, tempi e sottotitoli.

python -X utf8 -m unittest discover -s strumenti/studio_media/video_guida -p "test_*.py" -v
"""
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pronuncia import frasi, normalizza, segmenti  # noqa: E402
import genera_video as gv  # noqa: E402


class Pronuncia(unittest.TestCase):
    def test_numeri_all_italiana(self):
        self.assertEqual(normalizza("Tutti i 1.024 pixel"), "Tutti i 1024 pixel")
        self.assertEqual(normalizza("vale circa −0,917."), "vale circa meno 0 virgola 917.")
        self.assertIn("71 virgola 63 per cento", normalizza("arriva al 71,63%"))
        self.assertIn("da 0 fino a 255", normalizza("da 0–255"))
        self.assertEqual(normalizza("i pixel sono 50 176, e 67 000 esempi"),
                         "i pixel sono cinquantamila centosettantasei, e sessantasettemila esempi")
        self.assertEqual(normalizza("1.048.576 pesi e 10.000 passi, 98.304 valori"),
                         "un milione quarantottomila cinquecentosettantasei pesi e diecimila passi, "
                         "novantottomila trecentoquattro valori")
        self.assertEqual(normalizza("10.175.362 parametri"),
                         "dieci milioni centosettantacinquemila trecentosessantadue parametri")
        self.assertEqual(normalizza("ne ha 2 500, nel 2021"), "ne ha 2500, nel 2021")

    def test_potenze_e_citazioni(self):
        self.assertEqual(normalizza("con lr 4 × 10⁻³, il"), "con learning rate 4 per 10 alla meno 3, il")
        self.assertEqual(normalizza("frequenza 2^k: con 64 bande 2⁶⁴."), "frequenza 2 alla k: con 64 bande 2 alla 64.")
        self.assertEqual(normalizza("costa N² e M^2"), "costa enne al quadrato e emme al quadrato")
        self.assertEqual(normalizza("su ImageNet (p. 6)."), "su imagenet, pagina 6.")
        self.assertEqual(normalizza("il prodotto QK^T"), "il prodotto cu kappa trasposta")
        self.assertEqual(normalizza("da M² a M · N, cioè M²/N²"),
                         "da emme al quadrato a emme per enne, cioè emme al quadrato diviso enne al quadrato")
        self.assertEqual(normalizza("taglio a ± 2σ, se |Δ| > 2,78"),
                         "taglio a più o meno 2 sigma, se valore assoluto di delta maggiore di 2 virgola 78")
        self.assertEqual(normalizza("1 @.@ 7 e <unk> nel testo"), "1 chiocciola punto chiocciola 7 e unk nel testo")
        self.assertEqual(normalizza("batch da 512–8 192, 96 o 128"), "batch da 512 fino a 8192, 96 o 128")
        self.assertEqual(normalizza("512×1 024 latenti"), "512 per 1024 latenti")

    def test_formula_letta_di_seguito(self):
        self.assertEqual(normalizza("3 + 2 × (1 + 2 × 64) = 261"), "3 più 2 per 1 più 2 per 64 uguale 261")
        self.assertEqual(normalizza("(78/255 − 0,4914) / 0,2023"),
                         "78 diviso 255 meno 0 virgola 4914, diviso 0 virgola 2023")

    def test_run_sigle_e_identificatori(self):
        self.assertEqual(normalizza("e01 contro e29"), "e zero uno contro e 29")
        self.assertIn("esse ti esse bi", normalizza("STS-B"))
        self.assertIn("ai o", normalizza("Perceiver IO"))
        self.assertEqual(normalizza("La chiamata a _to_patches"), "La chiamata a to patches")
        self.assertIn("i di", normalizza("BASELINE_ID"))
        self.assertEqual(normalizza("Un batch [B, 3, 32, 32]."), "Un batch bi per 3 per 32 per 32.")
        self.assertEqual(normalizza("Punteggi [B, 1] e voti umani [B]."), "Punteggi bi per 1 e voti umani bi.")
        self.assertEqual(normalizza("le posizioni [1024, 258]."), "le posizioni 1024, 258.")

    def test_apostrofo_non_diventa_lettera(self):
        self.assertEqual(normalizza("L’etichetta"), "L'etichetta")

    def test_segmenti_inglesi(self):
        lingue = dict((p, l) for l, p in segmenti("la cross-attention legge le query dei token"))
        self.assertEqual(lingue["cross-attention"], "en")
        self.assertEqual(lingue["query"], "en")
        self.assertEqual(lingue["la"], "it")

    def test_frasi_non_spezza_abbreviazioni(self):
        self.assertEqual(frasi("Vale (es. 512) per N. Poi cambia."), ["Vale (es. 512) per N.", "Poi cambia."])
        self.assertEqual(frasi("Sale al 32,36%. Scende."), ["Sale al 32,36%.", "Scende."])


TAPPA = {
    "index": 9, "total": 18, "slug": "pixel", "part": "Il Perceiver", "title": "Dal gatto ai pixel",
    "intro": "Prima frase. Seconda frase.", "figureUrl": "/sito/studio/media/cifar-pixel.png", "alt": "",
    "caption": "Didascalia.", "flow": ["a", "b", "c"], "explanation": "Uno. Due.",
    "question": "Perché?", "answer": "Perché sì.", "chapter": 4, "next": "Dare una posizione al colore",
    "frames": [{"title": "F1", "caption": "C1.", "nodes": [{"id": "a", "label": "A", "x": 0, "y": 0}], "edges": []},
               {"title": "F2", "caption": "C2.", "nodes": [{"id": "a", "label": "A", "x": 0, "y": 0}], "edges": []}],
    "code": {"orale": "Da dire.", "steps": [{"label": "Passo", "path": "p.py", "start": 1, "end": 2,
                                              "code": "x = 1\ny = 2", "input": "In.", "output": "Out.", "explain": "Spiega."}]},
}


class Copione(unittest.TestCase):
    def test_ordine_delle_scene_e_testi_fedeli(self):
        scene = gv.copione(TAPPA)
        self.assertEqual([s["kind"] for s in scene],
                         ["cover", "figure", "flow", "frame", "frame", "code", "orale", "question", "outro"])
        self.assertIsNone(scene[3]["data"]["prev"])
        self.assertEqual(scene[4]["data"]["prev"]["nodes"][0]["id"], "a")
        testi = [u["text"] for s in scene for u in s["units"]]
        for originale in ("Prima frase.", "Didascalia.", "C2.", "Spiega.", "Perché sì.", "Da dire."):
            self.assertIn(originale, testi)

    def test_tempi_senza_sovrapposizioni_e_pausa_della_domanda(self):
        scene = gv.copione(TAPPA)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "f.wav"
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(gv.RATE)
                w.writeframes(b"\0\0" * gv.RATE)
            voci = {f"{si}.{ui}": {"duration": 1.0, "wav": str(wav), "spoken": u["text"]}
                    for si, s in enumerate(scene) for ui, u in enumerate(s["units"]) if u["text"]}
            linea, durata, clip = gv.tempi(scene, voci)
            fine = 0
            for sc in linea:
                self.assertGreaterEqual(sc["start"], fine - 1e-6)
                for c in sc["cues"]:
                    self.assertTrue(sc["start"] <= c["start"] < c["end"] <= sc["end"])
                fine = sc["end"]
            domanda = next(s for s in linea if s["kind"] == "question")
            self.assertAlmostEqual(domanda["data"]["pauseEnd"] - domanda["data"]["pauseStart"], gv.PAUSA_DOMANDA)
            uscita = Path(tmp) / "voce.wav"
            gv.mixa(clip, durata, uscita)
            with wave.open(str(uscita), "rb") as w:
                self.assertAlmostEqual(w.getnframes() / w.getframerate(), durata, places=2)
            gv.sottotitoli(linea, Path(tmp) / "t")
            vtt = (Path(tmp) / "t.vtt").read_text(encoding="utf-8")
            self.assertTrue(vtt.startswith("WEBVTT"))
            self.assertIn("Perché sì.", vtt)


if __name__ == "__main__":
    unittest.main()
