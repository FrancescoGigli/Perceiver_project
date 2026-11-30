# Video animati e narrati della guida

Questa cartella produce 19 video in italiano:

- le 18 tappe dello Studio guidato, dalle basi del Transformer alla prova orale;
- un video finale sui risultati delle 42 run.

Ogni video segue la sua tappa scena per scena: copertina, figura, ragionamento,
fotogrammi animati, codice reale, frase per l'orale, domanda con pausa e risposta.

I testi vengono da `sito/studio/ripasso-*.js` e dalla sezione «Come si leggono i
risultati» del `README.md`, senza riscritture. Cambia solo la pronuncia
(`pronuncia.py`): per esempio 1.024 diventa «milleventiquattro», −0,917 diventa
«meno zero virgola novecentodiciassette», e01 diventa «e zero uno». I grafici dei
risultati leggono `progetto/results_reference.csv`. La banda di rumore segue
`progetto/analyze_v2.py`: una run è fuori banda se dista da e01 più di 2,78 punti.

## Comandi

Dalla radice del repository, con il Python di sistema (serve Playwright):

```powershell
python -X utf8 strumenti/studio_media/video_guida/genera_video.py --tappa pixel --solo-copione
python -X utf8 strumenti/studio_media/video_guida/genera_video.py --tappa pixel --voce microsoft
python -X utf8 strumenti/studio_media/video_guida/genera_video.py --tappa 19 --voce kokoro
python -X utf8 strumenti/studio_media/video_guida/genera_video.py --tappa tutte --voce microsoft
```

`--tappa` accetta lo slug, il numero da 1 a 19 oppure `tutte`.
`--anteprima 10,60,120` salva solo alcuni fotogrammi PNG, utile per i controlli.
I file esistenti non vengono sostituiti senza `--sovrascrivi`.

L'uscita va in `%USERPROFILE%\Downloads\Perceiver-video\guida\`, fuori dal repository.
Per ogni video ci sono:

- un MP4 H.264/AAC 1920×1080, con sottotitoli selezionabili;
- i file VTT e SRT;
- il piano JSON, letto dal player dello Studio per saltare da un passaggio all'altro.

## Voci

| `--voce` | Voce | Dove gira |
|---|---|---|
| `microsoft` | it-IT-DiegoNeural (edge-tts) | servizio Microsoft: il testo viene inviato online; voce solo italiana, sempre nella stessa lingua (la Multilingual cambiava lingua sulle frasi brevi) |
| `kokoro` | im_nicola (Kokoro 82M) | sul PC, offline; i termini inglesi passano da eSpeak in inglese |

Il runtime della voce sta fuori dal repository, in `C:\Users\<utente>\PerceiverTutor\voice`.
Contiene il venv con `kokoro-onnx`, `misaki-fork[en]`, `soundfile`, `edge-tts` e i file
`kokoro-v1.0.onnx` e `voices-v1.0.bin`. Si può spostare impostando `PERCEIVER_VOICE_ROOT`.
Le frasi già sintetizzate restano in una cache accanto ai video e si riusano.

## Come funziona

`stage.html` è un palco 1280×720 senza transizioni CSS. `genera_video.py` misura
la durata di ogni frase sintetizzata, costruisce la linea del tempo e chiama
`stage.seek(t)` per ogni fotogramma. Lo cattura a 1,5× e lo passa a FFmpeg.
Video e voce restano così sincronizzati, a qualunque velocità giri il PC.
I sottotitoli si aggiungono dopo, senza ricodificare.

## Test

```powershell
python -X utf8 -m unittest discover -s strumenti/studio_media/video_guida -p "test_*.py" -v
```

I test controllano pronuncia, divisione in frasi, copione, tempi senza
sovrapposizioni, audio e sottotitoli. Non avviano né la voce né il browser.
