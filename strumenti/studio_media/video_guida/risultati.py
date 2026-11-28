"""Copione del video «I risultati del progetto».

Il parlato viene dalla sezione «Come si leggono i risultati» del README, frase
per frase. I grafici usano solo progetto/results_reference.csv:
test_accuracy per CIFAR-10, val_accuracy (dev ufficiale) per GLUE.
La banda di rumore segue analyze_v2.py: una run è fuori banda se dista da e01
più dell'escursione fra i tre seed della base.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from pronuncia import frasi

SLUG = "risultati-progetto"
TITOLO = "I risultati del progetto"


def _pulisci(md: str) -> str:
    t = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", "", md)       # rimandi esterni: solo sul sito
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = t.replace("**", "").replace("`", "")
    t = re.sub(r"\s+", " ", t).strip()
    return re.sub(r"\s+([.,;:])", r"\1", t)


def sezione(readme: Path) -> tuple[dict, list[tuple[str, str]]]:
    testo = readme.read_text(encoding="utf-8")
    m = re.search(r"^## Come si leggono i risultati\n(.*?)^## ", testo, re.S | re.M)
    if not m:
        raise SystemExit("README: sezione «Come si leggono i risultati» non trovata.")
    blocchi = [b.strip() for b in re.split(r"\n\s*\n", m.group(1)) if b.strip()]
    righe, paragrafi = [], {}
    attesi = {
        "banda": "Prima di ogni confronto viene la banda di rumore.",
        "24": "Delle 24 run su CIFAR-10",
        "nessuna": "Nessuna configurazione batte il baseline",
        "scomodo": "Il confronto scomodo va detto per primo.",
        "cola": "Su CoLA conta anche la classe minoritaria.",
        "stato": "Stato: 42 run su 42.",
        "coerente": "Il confronto più coerente col paper",
        "sei": "Sei differenze dai paper",
    }
    for b in blocchi:
        if b.startswith("|"):
            for riga in b.splitlines():
                celle = [c.strip() for c in riga.strip().strip("|").split("|")]
                if len(celle) == 2 and celle[0] and not set(celle[0]) <= set("-: "):
                    righe.append((_pulisci(celle[0]), _pulisci(celle[1])))
            continue
        pulito = _pulisci(b)
        for chiave, inizio in attesi.items():
            if pulito.startswith(inizio):
                paragrafi[chiave] = pulito
    mancanti = [k for k in attesi if k not in paragrafi]
    if mancanti or len(righe) < 5:
        raise SystemExit(f"README cambiato: mancano {mancanti or 'le righe della tabella'}; aggiorna risultati.py.")
    return paragrafi, righe


def dati(csv_path: Path) -> dict:
    with csv_path.open(encoding="utf-8") as f:
        return {r["run"]: r for r in csv.DictReader(f)}


def pct(x: float, simbolo: bool = True) -> str:
    return f"{x * 100:.2f}".replace(".", ",") + ("%" if simbolo else "")


def nome(run: str) -> str:
    sigla, _, resto = run.partition("_")
    return f"{sigla} · {resto.replace('_', ' ')}" if resto else sigla


def copione_risultati(repo: Path) -> tuple[dict, list[dict]]:
    par, righe = sezione(repo / "README.md")
    runs = dati(repo / "progetto" / "results_reference.csv")
    base = float(runs["e01_baseline"]["test_accuracy"])
    seeds = [float(runs[r]["test_accuracy"]) for r in ("e01_baseline", "e31_baseline_seed1", "e32_baseline_seed2")]
    banda = max(seeds) - min(seeds)
    cifar = sorted(((r, float(v["test_accuracy"])) for r, v in runs.items()
                    if re.match(r"e\d\d_", r) and v["test_accuracy"]), key=lambda x: -x[1])
    if len(cifar) != 24:
        raise SystemExit(f"Attese 24 run CIFAR-10, trovate {len(cifar)}.")

    def tono(run, v):
        if run == "e01_baseline":
            return "ref"
        return "out" if abs(v - base) > banda else ""

    voci_cifar = [{"label": nome(r), "value": v * 100, "text": pct(v), "tone": tono(r, v)} for r, v in cifar]
    scene = []

    def add(kind, chip, data, unita):
        scene.append({"kind": kind, "chip": chip, "data": data, "units": unita})

    def say(chiave, prefisso="s"):
        return frasi(par[chiave]) if isinstance(chiave, str) and chiave in par else frasi(chiave)

    stato = say("stato")
    add("cover", "", {"index": 19, "total": 19, "part": "Risultati", "title": TITOLO, "kicker": "Risultati · 42 run su 42",
                      "big": "42", "sentences": stato},
        [{"target": "head", "text": TITOLO + "."}] + [{"target": f"s{i}", "text": s} for i, s in enumerate(stato)])

    s = say("banda")
    add("bars", "Banda di rumore", {
        "title": "Tre seed della stessa ricetta", "chartTitle": "CIFAR-10, test",
        "items": [{"label": nome(r), "value": float(runs[r]["test_accuracy"]) * 100,
                   "text": pct(float(runs[r]["test_accuracy"])), "tone": "ref" if r == "e01_baseline" else ""}
                  for r in ("e01_baseline", "e31_baseline_seed1", "e32_baseline_seed2")],
        "min": 60, "max": 75, "step": 5, "labelWidth": 230,
        "band": {"from": min(seeds) * 100, "to": max(seeds) * 100, "label": f"escursione {pct(banda, False)} punti"},
        "sentences": s}, [{"target": f"s{i}", "text": x} for i, x in enumerate(s)])

    banda_ui = {"from": (base - banda) * 100, "to": (base + banda) * 100, "label": f"e01 ± {pct(banda, False)}"}
    s = say("24")
    add("bars", "24 run su CIFAR-10", {"title": "Chi esce dalla banda", "chartTitle": "CIFAR-10, accuratezza di test",
                                       "items": voci_cifar, "min": 30, "max": 80, "step": 10, "labelWidth": 230,
                                       "band": banda_ui, "sentences": s},
        [{"target": f"s{i}", "text": x} for i, x in enumerate(s)])

    s = say("nessuna")
    add("bars", "24 run su CIFAR-10", {"title": "Tutti gli effetti oltre il rumore sono negativi",
                                       "chartTitle": "CIFAR-10, accuratezza di test", "items": voci_cifar,
                                       "min": 30, "max": 80, "step": 10, "labelWidth": 230, "band": banda_ui,
                                       "focus": [nome("e29_no_pe"), nome("e02_permuted")], "sentences": s},
        [{"target": f"s{i}", "text": x} for i, x in enumerate(s)])

    add("table", "Risultati principali", {"rows": [{"k": k, "v": v} for k, v in righe]},
        [{"target": f"r{i}", "text": f"{k}: {v}"} for i, (k, v) in enumerate(righe)])

    s = say("scomodo")
    add("bars", "Il confronto scomodo", {
        "title": "CNN e Perceiver sugli stessi dati", "chartTitle": "CIFAR-10, accuratezza di test",
        "items": [{"label": "ResNet-18 · cnn baseline", "value": float(runs["cnn_baseline"]["test_accuracy"]) * 100,
                   "text": pct(float(runs["cnn_baseline"]["test_accuracy"])), "tone": "good"},
                  {"label": nome("e01_baseline"), "value": base * 100, "text": pct(base), "tone": "ref"}],
        "min": 0, "max": 100, "step": 20, "labelWidth": 230, "sentences": s},
        [{"target": f"s{i}", "text": x} for i, x in enumerate(s)])

    s = say("cola")
    add("flow", "CoLA", {"flow": ["721 su 1.043 corrette", "Matthews 0 e 0,0364", "Medie 62,49 e 65,87"], "sentences": s},
        [{"target": f"s{i}", "text": x} for i, x in enumerate(s)])

    glue = [("SST-2", "io_glue_sst2", True), ("CoLA (acc.)", "io_glue_cola", True), ("MRPC", "io_glue_mrpc", True),
            ("STS-B (Pearson)", "io_glue_stsb", False), ("QQP", "io_glue_qqp", True), ("MNLI", "io_glue_mnli", True),
            ("QNLI", "io_glue_qnli", True), ("RTE", "io_glue_rte", True)]
    valori = [float(runs[r]["val_accuracy"]) for _, r, _ in glue]
    media = sum(valori) / len(valori)
    multi = float(runs["io_glue_multitask"]["val_accuracy"])
    voci_glue = [{"label": e, "value": float(runs[r]["val_accuracy"]) * 100, "text": pct(float(runs[r]["val_accuracy"]), p), "tone": ""}
                 for e, r, p in glue] + [
        {"label": "Media task separati", "value": media * 100, "text": pct(media, False), "tone": "ref"},
        {"label": "Multitask", "value": multi * 100, "text": pct(multi, False), "tone": "good"}]
    coerente = say("coerente")
    taglio = next((i for i, x in enumerate(coerente) if x.startswith("La media però nasconde")), len(coerente))
    prima, dopo = coerente[:taglio], coerente[taglio:]
    add("bars", "GLUE", {"title": "Un modello per otto task", "chartTitle": "GLUE dev, fine-tuning separati",
                         "items": voci_glue, "min": 0, "max": 100, "step": 20, "labelWidth": 200, "sentences": prima,
                         "focus": ["Media task separati", "Multitask"]},
        [{"target": f"s{i}", "text": x} for i, x in enumerate(prima)])
    if dopo:
        add("bars", "GLUE", {"title": "Dove sta il guadagno", "chartTitle": "GLUE dev, fine-tuning separati",
                             "items": voci_glue, "min": 0, "max": 100, "step": 20, "labelWidth": 200, "sentences": dopo,
                             "focus": ["STS-B (Pearson)", "RTE", "MRPC"]},
            [{"target": f"s{i}", "text": x} for i, x in enumerate(dopo)])

    s = say("sei")
    add("list", "Differenze dai paper", {"items": [
        "MLP largo 4 volte (il paper 1)", "Profondità che cresce con le letture (run su T)",
        "Fourier a 6 bande su ModelNet40 (il paper 64)", "Scala e traslazione di ModelNet40 annullate",
        "MLM su byte singoli, non parole intere", "Padding GLUE non mascherato"], "sentences": s},
        [{"target": f"s{i}", "text": x} for i, x in enumerate(s)])

    add("outro", "", {"index": 19, "total": 19, "label": "Fine dei risultati", "next": None},
        [{"target": "next", "text": "Hai completato la guida."}])
    meta = {"index": 19, "total": 19, "part": "Risultati", "title": TITOLO, "slug": SLUG,
            "kicker": "Risultati · 42 run su 42", "chapter": 44}
    return meta, scene
