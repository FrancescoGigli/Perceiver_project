"use strict";
// Palco deterministico: genera_video.py chiama stage.load(timeline) e poi
// stage.seek(t) per ogni fotogramma. Lo stato visibile dipende solo da t.
(() => {
  const $ = id => document.getElementById(id);
  const stageEl = $("stage"), sceneEl = $("scene");
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const easeOut = p => 1 - Math.pow(1 - clamp(p), 3);
  const ease = p => { p = clamp(p); return p < .5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2; };
  const lerp = (a, b, p) => a + (b - a) * p;
  const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

  // ---------- Fonti: le 18 tappe nell'ordine dello Studio (prima il Transformer).
  function source() {
    const basi = window.perceiverBasi || [], progetto = window.perceiverRipasso || [];
    const scene = window.perceiverSceneProgetto || {}, codice = window.perceiverRipassoCodice || {};
    const tutte = [
      ...basi.map(x => ({...x, part: "Il Transformer"})),
      ...progetto.map(x => ({...x, part: "Il Perceiver", frames: scene[x.slug] || []}))
    ];
    return tutte.map((x, i) => ({
      index: i + 1, total: tutte.length, slug: x.slug, part: x.part, title: x.title,
      intro: x.intro, figure: x.figure || null,
      figureUrl: x.figure ? new URL(x.figure, location.origin + "/sito/studio/").pathname : null,
      alt: x.alt || "", caption: x.caption || "", flow: x.flow || [], explanation: x.explanation || "",
      question: x.question || "", answer: x.answer || "", chapter: x.chapter, stepId: x.stepId,
      frames: (x.frames || []).map(f => ({title: f.title, caption: f.caption, nodes: f.nodes, edges: f.edges})),
      code: codice[x.slug] || null
    }));
  }

  // ---------- Frasi evidenziate in base ai tempi della voce.
  function sayHTML(sentences, prefix = "s") {
    return sentences.map((s, i) => `<span class="say" data-cue="${prefix}${i}">${esc(s)}</span>`).join(" ");
  }

  function cueState(scene, t) {
    // La frase resta "attuale" fino all'inizio della successiva: niente vuoti visivi.
    const cues = scene.cues;
    let active = -1;
    for (let i = 0; i < cues.length; i++) if (cues[i].start <= t) active = i;
    return {active, order: new Map(cues.map((c, i) => [c.target, i]))};
  }

  function applySay(root, scene, t) {
    const {active, order} = cueState(scene, t);
    root.querySelectorAll("[data-cue]").forEach(el => {
      const i = order.get(el.dataset.cue);
      el.classList.toggle("now", i === active);
      el.classList.toggle("past", i !== undefined && i < active);
    });
    return {active, order};
  }

  function cueStart(scene, target) {
    const c = scene.cues.find(c => c.target === target);
    return c ? c.start - scene.start : null;
  }

  function fit(el, maxHeight, minSize = 15) {
    let size = parseFloat(getComputedStyle(el).fontSize);
    while (el.scrollHeight > maxHeight && size > minSize) {
      size -= 1;
      el.style.fontSize = size + "px";
    }
  }

  function enter(el, lt, delay = 0, dur = .45, dy = 12) {
    const p = easeOut((lt - delay) / dur);
    el.style.opacity = p;
    el.style.transform = `translateY(${(1 - p) * dy}px)`;
    return p;
  }

  // ---------- Evidenziazione del codice Python (solo colori, testo invariato).
  const KW = new Set("def return class if elif else for while in import from as with not and or is None True False self lambda yield try except finally raise pass break continue assert global nonlocal".split(" "));
  function highlight(line) {
    const out = [];
    const re = /(#.*$)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)|([A-Za-z_][A-Za-z0-9_]*)(?=\s*\()|([A-Za-z_][A-Za-z0-9_]*)|([\s\S])/g;
    let m;
    while ((m = re.exec(line))) {
      if (m[1]) out.push(`<span class="tok-com">${esc(m[1])}</span>`);
      else if (m[2]) out.push(`<span class="tok-str">${esc(m[2])}</span>`);
      else if (m[3]) out.push(`<span class="tok-num">${esc(m[3])}</span>`);
      else if (m[4]) out.push(KW.has(m[4]) ? `<span class="tok-kw">${esc(m[4])}</span>` : `<span class="tok-call">${esc(m[4])}</span>`);
      else if (m[5]) out.push(KW.has(m[5]) ? `<span class="tok-kw">${esc(m[5])}</span>` : esc(m[5]));
      else out.push(esc(m[6]));
    }
    return out.join("");
  }

  // ---------- Schema: posizioni calcolate, così si possono interpolare tra fotogrammi.
  const DIAG = {x: 48, y: 96, w: 744, h: 560, pad: 30};
  function layout(nodes) {
    const xs = nodes.map(n => n.x), ys = nodes.map(n => n.y);
    const left = Math.min(...xs), top = Math.min(...ys);
    const C = Math.max(...xs) - left + 1, R = Math.max(...ys) - top + 1;
    const innerW = DIAG.w - 2 * DIAG.pad, innerH = DIAG.h - 2 * DIAG.pad;
    const cellW = innerW / C, cellH = Math.min(innerH / R, 168);
    const w = C === 1 ? 320 : C === 2 ? 270 : 204;
    const h = nodes.some(n => Number.isFinite(n.bar)) ? 112 : 100;
    const blockTop = DIAG.pad + (innerH - cellH * R) / 2;
    const map = new Map();
    for (const n of nodes) {
      map.set(n.id, {col: n.x, row: n.y, w, h,
        x: DIAG.pad + (n.x - left + .5) * cellW,
        y: blockTop + (n.y - top + .5) * cellH});
    }
    return {map, gapX: Math.max(12, (cellW - w) / 2), gapY: Math.max(10, (cellH - h) / 2)};
  }

  // Stesso instradamento delle frecce dello Studio (ripasso-animazioni.js).
  function connector(a, b, boxes, gapX, gapY) {
    const dirX = Math.sign(b.col - a.col), dirY = Math.sign(b.row - a.row);
    const xA = a.x + dirX * (a.w / 2 + 1), xB = b.x - dirX * (b.w / 2 + 6);
    const yA = a.y + dirY * (a.h / 2 + 1), yB = b.y - dirY * (b.h / 2 + 6);
    if (dirY === 0) {
      const between = boxes.some(c => c.row === a.row && (c.col - a.col) * (c.col - b.col) < 0);
      if (!between) return `M${xA},${a.y} L${xB},${b.y}`;
      const lane = Math.min(...boxes.filter(c => c.row === a.row).map(c => c.y - c.h / 2)) - gapY;
      return `M${a.x},${a.y - a.h / 2 - 1} V${lane} H${b.x} V${b.y - b.h / 2 - 6}`;
    }
    if (dirX === 0) {
      const between = boxes.some(c => c.col === a.col && (c.row - a.row) * (c.row - b.row) < 0);
      if (!between) return `M${a.x},${yA} L${b.x},${yB}`;
      const side = a.col === 2 ? -1 : 1;
      const lane = a.x + side * (a.w / 2 + gapX);
      return `M${a.x + side * (a.w / 2 + 1)},${a.y} H${lane} V${b.y} H${b.x + side * (b.w / 2 + 6)}`;
    }
    const columnLane = xA + dirX * gapX;
    const rowBoxes = boxes.filter(c => c.row === b.row);
    const rowLane = dirY > 0 ? Math.min(...rowBoxes.map(c => c.y - c.h / 2)) - gapY
      : Math.max(...rowBoxes.map(c => c.y + c.h / 2)) + gapY;
    return `M${xA},${a.y} H${columnLane} V${rowLane} H${b.x} V${yB}`;
  }

  // ---------- Costruttori delle scene. Ognuno restituisce update(lt).
  const builders = {};

  builders.cover = (scene, meta) => {
    const d = scene.data;
    stageEl.classList.add("dark", "notop");
    sceneEl.innerHTML = `
      <div class="cover-big" id="c-big">${esc(d.big || String(d.index).padStart(2, "0"))}</div>
      <div class="abs" style="left:96px;top:118px;width:1060px">
        <div class="cover-num" id="c-num">${esc(d.kicker || `Tappa ${d.index} di ${d.total} · ${d.part}`)}</div>
        <h1 class="cover-title" id="c-title">${esc(d.title)}</h1>
        <div class="cover-rule" id="c-rule" style="margin:28px 0 30px"></div>
        <p class="cover-text" id="c-text" style="width:760px">${d.sentences.map((s, i) => `<span class="say" data-cue="s${i}" data-i="${i}">${esc(s)}</span>`).join(" ")}</p>
      </div>`;
    const text = $("c-text");
    fit(text, 330, 18);
    const spans = [...text.querySelectorAll("[data-cue]")];
    const dur = scene.end - scene.start;
    return lt => {
      const big = easeOut(lt / 1.2);
      $("c-big").style.opacity = big;
      $("c-big").style.transform = `translateX(${(1 - big) * 40 - 18 * ease(lt / dur)}px)`;
      enter($("c-num"), lt, 0, .5);
      enter($("c-title"), lt, .12, .7, 26);
      const r = easeOut((lt - .45) / .5);
      $("c-rule").style.width = (84 * r) + "px";
      applySay(text, scene, scene.start + lt);
      spans.forEach(sp => {
        const st = cueStart(scene, sp.dataset.cue);
        sp.style.opacity = st === null ? 1 : easeOut((lt - st + .25) / .45);
      });
    };
  };

  builders.figure = (scene) => {
    const d = scene.data;
    sceneEl.innerHTML = `
      <div class="abs card figure-box" id="f-box" style="left:48px;top:96px;width:744px;height:560px">
        <img id="f-img" src="${esc(d.src)}" alt="">
      </div>
      <div class="abs" id="f-side" style="left:828px;top:104px;width:404px;height:552px">
        <p class="label">Guarda la figura</p>
        <p class="body-text" id="f-text">${sayHTML(d.sentences)}</p>
      </div>`;
    fit($("f-text"), 510, 16);
    const dur = scene.end - scene.start;
    return lt => {
      enter($("f-box"), lt, 0, .5, 16);
      enter($("f-side"), lt, .15, .5);
      const p = ease(lt / dur);
      $("f-img").style.transform = `scale(${1 + .055 * p}) translate(${-6 * p}px, ${-4 * p}px)`;
      applySay($("f-text"), scene, scene.start + lt);
    };
  };

  builders.flow = (scene) => {
    const d = scene.data, n = d.flow.length || 1;
    const gap = 64, chipW = (1184 - gap * (n - 1)) / n;
    let chips = "";
    d.flow.forEach((f, i) => {
      const x = 48 + i * (chipW + gap);
      chips += `<div class="abs flow-chip" data-chip="${i}" style="left:${x}px;top:100px;width:${chipW}px;height:96px">${esc(f)}</div>`;
      if (i < n - 1) chips += `<svg class="abs flow-arrow" data-arrow="${i}" style="left:${x + chipW + 10}px;top:130px;width:${gap - 20}px;height:36px" viewBox="0 0 44 36"><path d="M2 18 H34" stroke="currentColor" stroke-width="4" stroke-linecap="round"/><path d="M28 8 L40 18 L28 28" fill="none" stroke="currentColor" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    });
    sceneEl.innerHTML = chips + `
      <div class="abs card" id="x-card" style="left:48px;top:226px;width:1184px;height:430px;padding:30px 40px">
        <p class="label navy">Il ragionamento</p>
        <p class="body-text" id="x-text" style="font-size:25px">${sayHTML(d.sentences)}</p>
      </div>`;
    fit($("x-text"), 340, 17);
    const dur = scene.end - scene.start;
    return lt => {
      sceneEl.querySelectorAll("[data-chip]").forEach(el => {
        const i = Number(el.dataset.chip);
        enter(el, lt, .1 + i * .28, .45, 14);
        // I tre passaggi si accendono in ordine lungo la spiegazione.
        el.classList.toggle("on", lt >= .6 + (dur - 1.2) * i / n);
      });
      sceneEl.querySelectorAll("[data-arrow]").forEach(el => {
        el.style.opacity = easeOut((lt - .3 - Number(el.dataset.arrow) * .28) / .4);
      });
      enter($("x-card"), lt, .35, .5);
      applySay($("x-text"), scene, scene.start + lt);
    };
  };

  builders.frame = (scene) => {
    const d = scene.data;
    const cur = layout(d.nodes), prev = d.prev ? layout(d.prev.nodes) : null;
    const prevIds = new Set(d.prev ? d.prev.nodes.map(n => n.id) : []);
    const curIds = new Set(d.nodes.map(n => n.id));
    const prevEdges = new Set(d.prev ? d.prev.edges.map(e => e.join(">")) : []);
    const dots = Array.from({length: d.n}, (_, i) => `<i class="${i + 1 === d.k ? "on" : i + 1 < d.k ? "done" : ""}"></i>`).join("");
    const all = [...d.nodes.map(n => ({n, gone: false})),
      ...(d.prev ? d.prev.nodes.filter(n => !curIds.has(n.id)).map(n => ({n, gone: true})) : [])];
    sceneEl.innerHTML = `
      <div class="abs panel diagram" id="d-box" style="left:${DIAG.x}px;top:${DIAG.y}px;width:${DIAG.w}px;height:${DIAG.h}px">
        <svg class="edges" id="d-edges"><defs><marker id="arrow" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="11" markerHeight="11" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L10 5 L0 10 L2.6 5 Z" fill="#1a237e"/></marker></defs></svg>
        ${all.map(({n, gone}, i) => `<div class="node${n.active && !gone ? " active" : ""}" data-node="${esc(n.id)}" data-gone="${gone}" data-i="${i}">
          <strong>${esc(n.label)}</strong>${n.detail ? `<span class="detail">${esc(n.detail)}</span>` : ""}
          ${Number.isFinite(n.bar) && !gone ? `<span class="meter"><i style="width:0"></i></span>` : ""}</div>`).join("")}
      </div>
      <div class="abs" id="d-side" style="left:824px;top:100px;width:408px;height:556px">
        <p class="frame-count">Fotogramma ${d.k} di ${d.n}</p>
        <div class="dots">${dots}</div>
        <h2 class="frame-title" id="d-title"><span class="say" data-cue="title">${esc(d.title)}</span></h2>
        <p class="body-text" id="d-text" style="font-size:22px">${sayHTML(d.sentences)}</p>
      </div>`;
    const titleH = $("d-title").offsetHeight;
    fit($("d-text"), 556 - 92 - titleH, 15);
    const svg = $("d-edges");
    const edgeEls = d.edges.map(([a, b]) => {
      const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
      p.dataset.key = a + ">" + b;
      svg.append(p);
      return {a, b, el: p, fresh: !prevEdges.has(a + ">" + b)};
    });
    const nodeEls = [...sceneEl.querySelectorAll("[data-node]")];
    const meterOf = new Map(d.nodes.filter(n => Number.isFinite(n.bar)).map(n => [n.id, n.bar]));
    const freshOrder = new Map(d.nodes.filter(n => !prevIds.has(n.id)).map((n, i) => [n.id, i]));

    return lt => {
      const continuing = Boolean(d.prev);
      if (!continuing) enter($("d-box"), lt, 0, .45, 14);
      else { $("d-box").style.opacity = 1; $("d-box").style.transform = "none"; }
      enter($("d-side"), lt, continuing ? .05 : .15, .45, 10);
      const move = ease(lt / .8);
      const boxes = new Map();
      for (const el of nodeEls) {
        const id = el.dataset.node, gone = el.dataset.gone === "true";
        let box, opacity = 1, scale = 1;
        if (gone) {
          box = prev.map.get(id);
          opacity = 1 - easeOut(lt / .35);
        } else if (prev && prev.map.has(id)) {
          const a = prev.map.get(id), b = cur.map.get(id);
          box = {...b, x: lerp(a.x, b.x, move), y: lerp(a.y, b.y, move), w: lerp(a.w, b.w, move), h: lerp(a.h, b.h, move)};
        } else {
          box = cur.map.get(id);
          const delay = (continuing ? .35 : .2) + (freshOrder.get(id) || 0) * .12;
          const p = easeOut((lt - delay) / .45);
          opacity = p;
          scale = .86 + .14 * p;
        }
        if (!gone) boxes.set(id, box);
        el.style.left = (box.x - box.w / 2) + "px";
        el.style.top = (box.y - box.h / 2) + "px";
        el.style.width = box.w + "px";
        el.style.height = box.h + "px";
        el.style.opacity = opacity;
        let glow = "";
        if (el.classList.contains("active")) {
          const pulse = .5 + .5 * Math.sin(lt * Math.PI * 2 / 1.8);
          glow = `0 0 0 ${4 + 5 * pulse}px rgba(230,81,0,${.10 + .08 * pulse}), `;
        }
        el.style.boxShadow = glow + "0 6px 18px rgba(20,24,60,.08)";
        el.style.transform = `scale(${scale})`;
        const meter = el.querySelector(".meter i");
        if (meter) meter.style.width = (meterOf.get(id) * 100 * easeOut((lt - .7) / .9)) + "%";
      }
      const list = [...boxes.values()];
      for (const e of edgeEls) {
        const A = boxes.get(e.a), B = boxes.get(e.b);
        if (!A || !B) continue;
        const dpath = connector(A, B, list, cur.gapX, cur.gapY);
        e.el.setAttribute("d", dpath);
        const len = e.el.getTotalLength();
        const p = e.fresh ? ease((lt - (continuing ? .7 : .75)) / .6) : 1;
        e.el.style.strokeDasharray = `${len}`;
        e.el.style.strokeDashoffset = `${len * (1 - p)}`;
        e.el.style.opacity = p > 0 ? 1 : 0;
        if (p > .97) e.el.setAttribute("marker-end", "url(#arrow)"); else e.el.removeAttribute("marker-end");
      }
      applySay($("d-side"), scene, scene.start + lt);
    };
  };

  builders.code = (scene) => {
    const d = scene.data;
    const lines = d.code.split("\n");
    const maxChars = Math.max(...lines.map(l => l.length), 20);
    const fs = Math.max(12, Math.min(20, Math.floor((1184 - 58 - 40) / (maxChars * .553))));
    const lh = Math.round(fs * 1.55);
    const cardH = 44 + 28 + lines.length * lh;
    const bottomTop = 140 + cardH + 18;
    const bottomH = 656 - bottomTop;
    sceneEl.innerHTML = `
      <div class="abs" id="k-head" style="left:48px;top:90px;width:1184px">
        <p class="frame-title" style="margin:0;font-size:26px"><span class="say" data-cue="label">${esc(d.label)}</span></p>
      </div>
      <div class="abs card code-card" id="k-card" style="left:48px;top:140px;width:1184px;height:${cardH}px">
        <div class="code-head"><span><b>${esc(d.path)}</b></span><span>righe ${d.start}–${d.end}</span></div>
        <div class="code-body">${lines.map((l, i) => `<div class="code-line" data-line="${i}" style="font-size:${fs}px;line-height:${lh}px"><span class="ln">${d.start + i}</span><span>${highlight(l) || " "}</span></div>`).join("")}</div>
      </div>
      <div class="abs" id="k-io" style="left:48px;top:${bottomTop}px;width:392px;height:${bottomH}px;display:flex;flex-direction:column;gap:12px">
        <div class="io-card" id="k-in"><p class="label navy">Entra</p><p><span class="say" data-cue="input">${esc(d.input)}</span></p></div>
        <div class="io-card" id="k-out"><p class="label green">Esce</p><p><span class="say" data-cue="output">${esc(d.output)}</span></p></div>
      </div>
      <div class="abs card" id="k-exp" style="left:464px;top:${bottomTop}px;width:768px;height:${bottomH}px;padding:18px 26px">
        <p class="body-text" id="k-text" style="font-size:21px">${sayHTML(d.sentences)}</p>
      </div>`;
    fit($("k-text"), bottomH - 36, 14);
    const io = $("k-io");
    [...io.querySelectorAll(".io-card p:last-child")].forEach(p => {
      p.style.fontSize = "17px";
      while (io.scrollHeight > bottomH && parseFloat(p.style.fontSize) > 12) p.style.fontSize = (parseFloat(p.style.fontSize) - 1) + "px";
    });
    const outStart = cueStart(scene, "output");
    return lt => {
      enter($("k-head"), lt, 0, .4);
      enter($("k-card"), lt, .08, .45);
      sceneEl.querySelectorAll("[data-line]").forEach(el => {
        const i = Number(el.dataset.line);
        const p = easeOut((lt - .35 - i * .11) / .3);
        el.style.opacity = p;
        el.style.transform = `translateX(${(1 - p) * 14}px)`;
      });
      enter($("k-in"), lt, .5, .45);
      enter($("k-out"), lt, outStart === null ? 1 : Math.max(.6, outStart - .2), .45);
      enter($("k-exp"), lt, .6, .45);
      const {active, order} = applySay(sceneEl, scene, scene.start + lt);
      $("k-in").classList.toggle("on", active === order.get("input"));
      $("k-out").classList.toggle("on", active === order.get("output"));
    };
  };

  builders.orale = (scene) => {
    const d = scene.data;
    sceneEl.innerHTML = `
      <div class="abs card" id="o-card" style="left:120px;top:110px;width:1040px;height:540px;padding:44px 64px 40px 150px">
        <div class="abs quote-mark" style="left:42px;top:24px">“</div>
        <p class="label">Da dire all’esame</p>
        <p class="body-text" id="o-text" style="font-size:29px;line-height:1.48;color:var(--primary)">${sayHTML(d.sentences)}</p>
      </div>`;
    fit($("o-text"), 420, 18);
    return lt => {
      enter($("o-card"), lt, 0, .55, 18);
      applySay($("o-text"), scene, scene.start + lt);
    };
  };

  builders.question = (scene) => {
    const d = scene.data;
    sceneEl.innerHTML = `
      <div class="abs" id="q-big" style="left:120px;top:150px;width:1040px">
        <p class="label">Domanda d’esame</p>
        <p class="q-text" id="q-text">${sayHTML(d.question, "q")}</p>
      </div>
      <div class="abs" id="q-ring" style="left:540px;top:430px;width:200px;text-align:center">
        <svg width="120" height="120" viewBox="0 0 120 120" style="display:block;margin:0 auto">
          <circle cx="60" cy="60" r="50" fill="none" stroke="#e8eaf6" stroke-width="9"/>
          <circle id="q-arc" cx="60" cy="60" r="50" fill="none" stroke="#e65100" stroke-width="9" stroke-linecap="round" transform="rotate(-90 60 60)" stroke-dasharray="314.16" stroke-dashoffset="0"/>
          <text id="q-sec" x="60" y="72" text-anchor="middle" font-size="34" font-weight="700" fill="#1a237e" font-family="Segoe UI"></text>
        </svg>
        <div class="ring-label" style="margin-top:10px">Prova a rispondere</div>
      </div>
      <div class="abs" id="q-small" style="left:48px;top:96px;width:1184px">
        <p class="label" style="margin-bottom:6px">Domanda d’esame</p>
        <p class="q-small">${esc(d.question.join(" "))}</p>
      </div>
      <div class="abs card" id="a-card" style="left:48px;width:1184px;padding:30px 40px">
        <p class="label green">Risposta</p>
        <p class="body-text" id="a-text" style="font-size:26px">${sayHTML(d.answer, "a")}</p>
      </div>`;
    fit($("q-text"), 250, 20);
    const smallH = $("q-small").offsetHeight;
    const aTop = 96 + smallH + 26;
    $("a-card").style.top = aTop + "px";
    fit($("a-text"), 656 - aTop - 100, 16);
    const ps = d.pauseStart, pe = d.pauseEnd;
    return lt => {
      const swap = ease((lt - pe) / .6);
      const big = enter($("q-big"), lt, 0, .5, 16);
      $("q-big").style.opacity = big * (1 - swap);
      const ring = easeOut((lt - ps + .1) / .35) * (1 - swap);
      $("q-ring").style.opacity = ring;
      const frac = clamp((lt - ps) / (pe - ps));
      $("q-arc").setAttribute("stroke-dashoffset", String(314.16 * frac));
      $("q-sec").textContent = String(Math.max(0, Math.ceil(pe - Math.max(ps, lt))));
      $("q-small").style.opacity = swap;
      $("a-card").style.opacity = easeOut((lt - pe - .2) / .5);
      $("a-card").style.transform = `translateY(${(1 - easeOut((lt - pe - .2) / .5)) * 16}px)`;
      applySay(sceneEl, scene, scene.start + lt);
    };
  };

  // Barre orizzontali: valori dal CSV delle 42 run, banda di rumore opzionale.
  builders.bars = (scene) => {
    const d = scene.data;
    const n = d.items.length;
    const box = {x: 48, y: 96, w: 760, h: 560};
    const titleTop = d.chartTitle ? 64 : 24, bottom = 46;
    const avail = box.h - titleTop - bottom;
    // Con poche barre le righe crescono e il grafico si centra nel riquadro.
    const rowH = Math.min(n <= 4 ? 84 : 56, avail / n);
    const top = titleTop + (n <= 4 ? (avail - n * rowH) / 2 : 0);
    const fs = Math.max(12, Math.min(19, Math.round(rowH * .52)));
    const labelW = d.labelWidth || 190;
    const valueW = 78;
    const trackW = box.w - 48 - labelW - valueW;
    const X = v => (v - d.min) / (d.max - d.min) * trackW;
    let ticks = "";
    for (let v = Math.ceil(d.min / d.step) * d.step; v <= d.max + 1e-9; v += d.step) {
      ticks += `<div class="tick" style="left:${X(v)}px"><span>${String(v).replace(".", ",")}</span></div>`;
    }
    const band = d.band ? `<div class="band" id="b-band" style="left:${X(d.band.from)}px;width:${X(d.band.to) - X(d.band.from)}px"></div>
      <div class="band-label" id="b-band-label" style="left:${X(d.band.from)}px;top:-26px">${esc(d.band.label)}</div>` : "";
    const rows = d.items.map((it, i) => `<div class="bar-row" data-row="${i}" style="top:${i * rowH}px;height:${rowH}px">
        <div class="bar-label" style="width:${labelW}px;font-size:${fs}px">${esc(it.label)}</div>
        <div class="bar-track"><div class="bar-fill ${it.tone || ""}" data-w="${X(it.value)}"></div>
        <div class="bar-value" style="font-size:${fs}px" data-x="${X(it.value)}">${esc(it.text)}</div></div></div>`).join("");
    sceneEl.innerHTML = `
      <div class="abs card" id="b-card" style="left:${box.x}px;top:${box.y}px;width:${box.w}px;height:${box.h}px">
        ${d.chartTitle ? `<p class="label navy" style="position:absolute;left:28px;top:22px;margin:0">${esc(d.chartTitle)}</p>` : ""}
        <div class="abs" style="left:${24 + labelW}px;top:${top}px;width:${trackW}px;height:${n * rowH}px">${ticks}${band}</div>
        <div class="abs" style="left:24px;top:${top}px;width:${box.w - 48}px;height:${n * rowH}px">${rows}</div>
      </div>
      <div class="abs" id="b-side" style="left:840px;top:100px;width:392px;height:556px">
        <h2 class="frame-title">${esc(d.title)}</h2>
        <p class="body-text" id="b-text" style="font-size:21px">${sayHTML(d.sentences)}</p>
      </div>`;
    const titleH = sceneEl.querySelector("#b-side .frame-title").offsetHeight;
    fit($("b-text"), 556 - titleH - 24, 14);
    const fills = [...sceneEl.querySelectorAll(".bar-fill")];
    const values = [...sceneEl.querySelectorAll(".bar-value")];
    const rowsEl = [...sceneEl.querySelectorAll("[data-row]")];
    const focus = new Set(d.focus || []);
    return lt => {
      enter($("b-card"), lt, 0, .45, 14);
      enter($("b-side"), lt, .15, .45);
      fills.forEach((f, i) => {
        const p = ease((lt - .35 - i * .045) / .7);
        f.style.width = (Number(f.dataset.w) * p) + "px";
        values[i].style.left = (Number(values[i].dataset.x) * p + 8) + "px";
        values[i].style.opacity = clamp((p - .6) / .4);
        const on = focus.has(d.items[i].label);
        const pulse = on ? .5 + .5 * Math.sin(lt * Math.PI * 2 / 1.8) : 0;
        rowsEl[i].style.background = on ? `rgba(230,81,0,${.06 + .06 * pulse})` : "transparent";
        rowsEl[i].style.borderRadius = "8px";
        rowsEl[i].style.opacity = focus.size && !on ? .55 + .45 * (1 - ease((lt - 1.4) / .6)) : 1;
      });
      if ($("b-band")) {
        const pb = easeOut((lt - .9 - n * .045) / .6);
        $("b-band").style.opacity = pb;
        $("b-band-label").style.opacity = pb;
      }
      applySay($("b-side"), scene, scene.start + lt);
    };
  };

  // Tabella dei risultati principali: ogni riga entra quando la voce la legge.
  builders.table = (scene) => {
    const d = scene.data;
    sceneEl.innerHTML = `<div class="abs" id="t-box" style="left:48px;top:92px;width:1184px;height:568px;display:flex;flex-direction:column;gap:4px">
      ${d.rows.map((r, i) => `<div class="t-row" data-cue="r${i}" style="font-size:19px"><span class="k">${esc(r.k)}</span><span class="v">${esc(r.v)}</span></div>`).join("")}</div>`;
    const tbox = $("t-box");
    let size = 19;
    while (tbox.scrollHeight > 568 && size > 13) {
      size -= 1;
      tbox.querySelectorAll(".t-row").forEach(r => { r.style.fontSize = size + "px"; r.style.paddingTop = r.style.paddingBottom = Math.round(size * .45) + "px"; });
    }
    const rows = [...tbox.querySelectorAll(".t-row")];
    return lt => {
      const {active, order} = cueState(scene, scene.start + lt);
      rows.forEach(r => {
        const st = cueStart(scene, r.dataset.cue);
        const p = easeOut((lt - (st ?? 0) + .2) / .4);
        r.style.opacity = .12 + .88 * p;
        r.style.transform = `translateX(${(1 - p) * 18}px)`;
        r.classList.toggle("on", order.get(r.dataset.cue) === active);
      });
    };
  };

  // Elenco numerato (le differenze dai paper) con la frase in basso.
  builders.list = (scene) => {
    const d = scene.data;
    const cols = 2, rowsN = Math.ceil(d.items.length / cols);
    sceneEl.innerHTML = `<div class="abs" id="l-grid" style="left:48px;top:96px;width:1184px;display:grid;grid-template-columns:1fr 1fr;gap:14px 18px">
        ${d.items.map((it, i) => `<div class="l-item" data-item="${i}"><b>${i + 1}</b><span>${esc(it)}</span></div>`).join("")}</div>
      <div class="abs card" id="l-card" style="left:48px;width:1184px;padding:22px 32px">
        <p class="body-text" id="l-text" style="font-size:21px">${sayHTML(d.sentences)}</p></div>`;
    const gridH = $("l-grid").offsetHeight;
    const cardTop = 96 + gridH + 22;
    $("l-card").style.top = cardTop + "px";
    $("l-card").style.height = (656 - cardTop) + "px";
    fit($("l-text"), 656 - cardTop - 44, 14);
    void rowsN;
    const dur = scene.end - scene.start;
    return lt => {
      sceneEl.querySelectorAll("[data-item]").forEach(el => {
        const i = Number(el.dataset.item);
        enter(el, lt, .3 + i * Math.min(1.2, (dur - 2) / (d.items.length + 1)), .45, 14);
      });
      enter($("l-card"), lt, .2, .45);
      applySay($("l-card"), scene, scene.start + lt);
    };
  };

  builders.outro = (scene) => {
    const d = scene.data;
    stageEl.classList.add("dark", "notop");
    sceneEl.innerHTML = `
      <div class="abs" style="left:96px;top:200px;width:1080px">
        <div class="cover-num" id="e-num">${esc(d.label || `Fine della tappa ${d.index} di ${d.total}`)}</div>
        ${d.next ? `<p class="cover-text" id="e-lead" style="margin-top:26px;color:#c5cae9"><span class="say past" data-cue="next">Prossima tappa</span></p>
        <h1 class="cover-title" id="e-title" style="font-size:48px">${esc(d.next)}</h1>`
        : `<h1 class="cover-title" id="e-title" style="font-size:48px">Hai completato la guida</h1>`}
      </div>`;
    return lt => {
      enter($("e-num"), lt, 0, .5);
      if ($("e-lead")) enter($("e-lead"), lt, .2, .5);
      enter($("e-title"), lt, .35, .6, 22);
    };
  };

  // ---------- Motore del tempo.
  let timeline = null, built = null, update = null;

  async function load(tl) {
    timeline = tl;
    built = null;
    const urls = [...new Set(tl.scenes.filter(s => s.kind === "figure").map(s => s.data.src))];
    await Promise.all(urls.map(u => new Promise((ok, ko) => {
      const img = new Image();
      img.onload = () => img.decode().then(ok, ok);
      img.onerror = () => ko(new Error("Figura non trovata: " + u));
      img.src = u;
    })));
    await document.fonts.ready;
    return {scenes: tl.scenes.length, duration: tl.duration};
  }

  function sceneAt(t) {
    const s = timeline.scenes;
    for (let i = s.length - 1; i >= 0; i--) if (t >= s[i].start) return i;
    return 0;
  }

  async function seek(t) {
    const i = sceneAt(t);
    const scene = timeline.scenes[i];
    if (built !== i) {
      stageEl.className = "";
      const m = timeline.meta;
      $("top-kicker").textContent = m.kicker || `Tappa ${m.index} di ${m.total} · ${m.part}`;
      $("top-title").textContent = m.title;
      $("top-chip").textContent = scene.chip || "";
      update = builders[scene.kind](scene, m);
      built = i;
      // Le immagini della scena devono essere decodificate prima della cattura.
      await Promise.all([...sceneEl.querySelectorAll("img")].map(img => img.decode().catch(() => {})));
    }
    update(Math.max(0, t - scene.start));
    $("progress").firstElementChild.style.width = (100 * clamp(t / timeline.duration)) + "%";
  }

  window.stage = {source, load, seek};
})();
