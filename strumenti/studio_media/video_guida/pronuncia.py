"""Pronuncia dei testi della guida per la voce sintetica.

Il testo mostrato a schermo resta quello delle fonti. Qui cambia solo il modo
di leggerlo: numeri all'italiana, simboli a parole, identificatori del codice
spezzati e termini inglesi marcati per la pronuncia inglese (motore Kokoro).
"""
from __future__ import annotations

import re

# Termini che un docente italiano pronuncia all'inglese. Minuscolo, parola intera.
INGLESE = set("""
transformer transformers perceiver attention self-attention cross-attention self cross
token tokens query queries key keys value values embedding embeddings encoder decoder
layer layers layernorm feature features batch batches checkpoint checkpoints softmax
training pre-training fine-tuning seed seeds dataset datasets byte bytes target mask masking
learned baseline accuracy loss head heads multi-head feed-forward weight sharing shared
dropout pooling patch patches mesh meshgrid forward backward view expand repeat stack
output input outputs inputs chunk unit dev set sum max argmax float std scaled indexing
axis with epoch best model loader proj out norm ff grad clip prob ids latents processed
decoded predicted buffer register apply latent stage make block list module modulelist
tensor totensor normalize normalizescale samplepoints imagenet wikitext pytorch python torch
einsum corrcoef randperm msel mseloss state dict split cat one-hot hot gelu lamb glue
cross-entropy entropy separator multitask pos encoding head index select load
compose to run runs logit logits test permute reshape label labels
resnet readme baseline validation positional prior cosine weight decay attend byte-level
from scratch ablation ablations trade-off masked language model models setup augmentation
pre-trained pretrained array arrays bottleneck output query-based paper papers
learning rate nerf
""".split())

# Sigle lette lettera per lettera all'italiana, oppure con la loro forma parlata.
SIGLE = {
    "STS-B": "esse ti esse bi", "SST-2": "esse esse ti due", "UTF-8": "u ti effe otto",
    "CIFAR-10": "Cifar dieci", "WikiText-103": "WikiText centotré", "ModelNet40": "ModelNet quaranta",
    "RGB": "erre gi bi", "GPU": "gi pi u", "CPU": "ci pi u", "MLM": "emme elle emme",
    "MLP": "emme elle pi", "CNN": "ci enne enne", "MRPC": "emme erre pi ci", "QQP": "cu cu pi",
    "QNLI": "cu enne elle i", "MNLI": "emme enne elle i", "RTE": "erre ti e", "ASCII": "aschi",
    "GELU": "gelu", "LAMB": "lamb", "GLUE": "glue", "CoLA": "Cola", "ViT": "vit",
    "GMAC": "giga mac", "MAC": "mac", "ID": "i di", "IO": "ai o", "PE": "pi e",
    "bfloat16": "bi float sedici", "LayerNorm": "layer norm", "ModuleList": "module list",
    "ToTensor": "to tensor", "MSELoss": "emme esse e loss", "PyTorch": "pytorch",
    "ResNet": "resnet", "ImageNet": "imagenet", "WikiText": "wikitext", "NeRF": "nerf", "QK": "cu kappa",
}
LETTERE = {"Q": "cu", "K": "kappa", "V": "vi", "L": "elle", "N": "enne", "M": "emme",
           "X": "ics", "B": "bi", "D": "di", "T": "ti", "C": "ci", "H": "acca", "W": "doppia vu",
           "S": "esse", "R": "erre", "P": "pi", "F": "effe", "G": "gi", "Z": "zeta", "Y": "ipsilon"}
CIFRE = "zero uno due tre quattro cinque sei sette otto nove".split()


UNITA = ("zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici "
         "quattordici quindici sedici diciassette diciotto diciannove").split()
DECINE = "_ _ venti trenta quaranta cinquanta sessanta settanta ottanta novanta".split()


def _sotto_mille(n: int) -> str:
    centinaia, resto = divmod(n, 100)
    parole = "" if centinaia == 0 else "cento" if centinaia == 1 else UNITA[centinaia] + "cento"
    if resto:
        if resto < 20:
            coda = UNITA[resto]
        else:
            decina, unita = divmod(resto, 10)
            coda = DECINE[decina]
            if unita in (1, 8):
                coda = coda[:-1]
            coda += UNITA[unita] if unita else ""
        if parole and coda.startswith("ott"):
            parole = parole[:-1]
        parole += coda
    if parole.endswith("tre") and n > 3:
        parole = parole[:-3] + "tré"
    return parole


def in_lettere(n: int) -> str:
    """Intero in lettere all'italiana: 67000 → sessantasettemila."""
    if n == 0:
        return "zero"
    milioni, resto = divmod(n, 1_000_000)
    migliaia, unita = divmod(resto, 1000)
    gruppi = []
    if milioni:
        gruppi.append("un milione" if milioni == 1 else f"{in_lettere(milioni)} milioni")
    if migliaia:
        gruppi.append("mille" if migliaia == 1 else re.sub("tré$", "tre", _sotto_mille(migliaia)) + "mila")
    if unita:
        gruppi.append(_sotto_mille(unita))
    return " ".join(gruppi)


APICI = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def _potenza(m: re.Match) -> str:
    """10⁻³ → 10 alla meno 3, 2^k → 2 alla k, N² → N al quadrato, QK^T → QK trasposta."""
    base, esponente = m.group(1), m.group(2).translate(APICI).replace("−", "-")
    if esponente == "T":
        return f"{base} trasposta"
    if esponente in ("2", "3"):
        return f"{base} al {'quadrato' if esponente == '2' else 'cubo'}"
    return f"{base} alla {esponente.replace('-', 'meno ').replace('+', '')}"


def _run_name(m: re.Match) -> str:
    prefisso, numero = m.group(1), m.group(2)
    parlato = {"e": "e", "mn": "emme enne", "io": "i o"}[prefisso]
    if numero.startswith("0"):
        return f"{parlato} zero {CIFRE[int(numero[1])]}"
    return f"{parlato} {int(numero)}"


def normalizza(testo: str) -> str:
    t = testo
    t = t.replace("’", "'").replace("«", "").replace("»", "").replace("“", "").replace("”", "")
    # Identificatori del codice: _to_patches → to patches, BASELINE_ID → BASELINE ID.
    t = re.sub(r"(?<=\w)_(?=\w)|(?<![\w])_(?=\w)", " ", t)
    for sigla, parlato in sorted(SIGLE.items(), key=lambda kv: -len(kv[0])):
        t = re.sub(rf"(?<![\w-]){re.escape(sigla)}(?![\w]|-[A-Za-z])", parlato, t)
    t = re.sub(r"\b(e|mn|io)(\d{2})\b", _run_name, t)
    t = re.sub(r"\bREADME\.md\b", "README", t)
    t = re.sub(r"(?<=[a-z])/(?=[A-Za-z])", " ", t)
    t = re.sub(r"\bvs\b\.?", "contro", t)
    t = re.sub(r"(\d)M\b", r"\1 milioni", t)
    t = re.sub(r"\bTab\. (\d)", r"tabella \1", t)
    t = t.replace("~", " circa ")
    # Segni del corpus WikiText: «1 @.@ 7» e il token <unk>.
    t = t.replace("@.@", " chiocciola punto chiocciola ").replace("@,@", " chiocciola virgola chiocciola ")
    t = re.sub(r"<(\w+)>", r"\1", t)
    t = re.sub(r"(\w|\))([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)", _potenza, t)
    t = re.sub(r"(\w|\))\^\{?([-−+]?\w+)\}?", _potenza, t)
    t = re.sub(r"\bpp\.\s?(?=\d)", "pagine ", t)
    t = re.sub(r"\bp\.\s?(?=\d)", "pagina ", t)
    t = re.sub(r"\blr\b", "learning rate", t)
    t = re.sub(r"(?<=%)\s/\s", ", ", t)
    # Migliaia con lo spazio (anche sottile): 50 176 → 50176, altrimenti la voce
    # legge due numeri («cinquanta, centosettantasei»).
    t = re.sub(r"(?<![\d.,])\d{1,3}(?:[    ]\d{3})+(?!\d)",
               lambda m: re.sub(r"[    ]", "", m.group(0)), t)
    # Migliaia all'italiana: 1.024 → 1024, 10.175.362 → 10175362.
    t = re.sub(r"(?<![\d,])\d{1,3}(?:\.\d{3})+(?![\d])", lambda m: m.group(0).replace(".", ""), t)
    # Da cinque cifre in su la voce Microsoft legge le cifre una per una: in lettere.
    t = re.sub(r"(?<![\w.,])\d{5,12}(?![\w]|[.,]\d)", lambda m: in_lettere(int(m.group(0))), t)
    # Forme dei tensori: [B, 1024, 261] → «bi per 1024 per 261». Lette con le virgole
    # («bi, 1024, 261») la voce Multilingual scambiava la frase per sloveno.
    t = re.sub(r"\[B((?:,\s*\d+)*)\]", lambda m: "B" + "".join(" per " + x for x in re.findall(r"\d+", m.group(1))), t)
    t = re.sub(r"(\d)\s?%", r"\1 per cento", t)
    t = re.sub(r"(\d)\s?–\s?(\d)", r"\1 fino a \2", t)
    t = re.sub(r"[−](?=\s?\d)", "meno ", t)
    t = re.sub(r"(?<=\d),(?=\d)", " virgola ", t)
    t = re.sub(r"(?<=[\d)\]])\s*/\s*(?=[\d(\[])", " diviso ", t)
    t = re.sub(r"\|([^|]{1,24})\|", r"valore assoluto di \1", t)
    t = re.sub(r"(?<=\d)(?=[σμλ])", " ", t)
    t = re.sub(r"\s*/\s*", " diviso ", t)
    t = re.sub(r"(?<=[\d)\s])\+(?=[\s\d(])", " più ", t)
    t = t.replace(" − ", " meno ")
    simboli = {"×": " per ", "≈": " circa ", "≤": " minore o uguale a ", "≥": " maggiore o uguale a ",
               "≪": " molto minore di ", "π": " pi greco ", "√": " radice di ", "²": " al quadrato",
               "ᵀ": " trasposta", "→": ", poi ", "=": " uguale ", ">": " maggiore di ", "<": " minore di ",
               "·": " per ", "±": " più o meno ", "@": " chiocciola ", "σ": "sigma", "Δ": "delta", "δ": "delta",
               "μ": "mu", "λ": "lambda", "α": "alfa", "β": "beta", "γ": "gamma", "ε": "epsilon", "θ": "theta",
               "τ": "tau", "Σ": "sigma"}
    for simbolo, parlato in simboli.items():
        t = t.replace(simbolo, parlato)
    # Nomi composti del codice: NormalizeScale → Normalize Scale.
    t = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", t)
    t = re.sub(r"\b([QKVLNMXBDTCHWSRPFGZY])\b(?!['])", lambda m: LETTERE[m.group(1)], t)
    t = re.sub(r"[\[\]]", " ", t)
    # Parentesi nei conti: si legge di seguito; la chiusa prima di «diviso» fa da pausa.
    t = re.sub(r"\((?=\s*[\d−-])", " ", t)
    t = re.sub(r"(?<=\d)\)(?=\s*diviso)", ",", t)
    t = re.sub(r"(?<=\d)\)", " ", t)
    t = t.replace("(", ", ").replace(")", ", ")
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r",(\s*,)+", ",", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    t = re.sub(r"^,\s*", "", t)
    t = re.sub(r",\s*([.!?;:])", r"\1", t)
    return t


def segmenti(testo: str) -> list[tuple[str, str]]:
    """Divide il testo già normalizzato in tratti italiani e parole inglesi."""
    pezzi: list[tuple[str, str]] = []
    for parola in re.findall(r"[\w'-]+|[^\w\s]+|\s+", testo):
        lingua = "en" if parola.lower().strip("-") in INGLESE else "it"
        if parola.isspace() or not re.search(r"\w", parola):
            lingua = pezzi[-1][0] if pezzi else "it"
        if pezzi and pezzi[-1][0] == lingua:
            pezzi[-1] = (lingua, pezzi[-1][1] + parola)
        else:
            pezzi.append((lingua, parola))
    return [(lingua, pezzo.strip()) for lingua, pezzo in pezzi if pezzo.strip()]


def frasi(testo: str) -> list[str]:
    """Spezza un paragrafo in frasi, senza tagliare abbreviazioni come «es.»."""
    testo = re.sub(r"\s+", " ", testo or "").strip()
    if not testo:
        return []
    parti = re.split(r"(?<=[.!?])\s+(?=[«\"“(]?[A-ZÀ-Ý0-9])", testo)
    uscita: list[str] = []
    for parte in parti:
        if uscita and re.search(r"\b(es|p|pag|cfr|fig|tab|vs)\.$", uscita[-1], re.I):
            uscita[-1] += " " + parte
        else:
            uscita.append(parte)
    return uscita
