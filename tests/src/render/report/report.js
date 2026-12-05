(() => {
  const items = [...document.querySelectorAll('.sb-item')];
  const tests = new Map([...document.querySelectorAll('.test')].map((t) => [t.id, t]));
  const rank = { fail: 0, unassessed: 1, known: 2, pass: 3 };
  // A tab the reader picked, which the next test opens where it has it.
  let pickedMode = null;
  let current = null;

  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const testItems = () => items.filter((a) => a.dataset.status && !a.classList.contains('hidden'));
  const statusOf = (e) => ['fail', 'unassessed', 'known', 'pass'].find((c) => e.classList.contains(c));
  const activeMode = () => current?.querySelector('.mode[data-mode]:not([hidden])');

  const showMode = (test, slug) => {
    test.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.mode === slug));
    test.querySelectorAll('.mode[data-mode]').forEach((m) => {
      m.hidden = m.dataset.mode !== slug;
      if (m.hidden) m.stopBlink?.();
      else m.open?.();
    });
  };

  const select = (id) => {
    const test = tests.get(id);
    if (!test) return;
    if (current && current !== test) {
      current.hidden = true;
      current.querySelectorAll('.mode').forEach((m) => m.stopBlink?.());
    }
    current = test;
    test.hidden = false;
    const tabs = [...test.querySelectorAll('.tab')];
    if (tabs.length) {
      const picked = tabs.find((t) => t.dataset.mode === pickedMode);
      const worst = tabs.reduce((a, b) => (rank[statusOf(b)] < rank[statusOf(a)] ? b : a));
      showMode(test, (picked ?? worst).dataset.mode);
    }
    items.forEach((a) => {
      const on = a.getAttribute('href') === `#${id}`;
      a.classList.toggle('active', on);
      if (on) a.scrollIntoView({ block: 'nearest' });
    });
    document.querySelector('.content').scrollTop = 0;
  };

  const route = () => {
    const id = decodeURIComponent(location.hash.slice(1));
    if (tests.has(id)) {
      select(id);
    } else {
      const first = testItems()[0] ?? items[0];
      if (first) select(first.getAttribute('href').slice(1));
    }
  };

  document.querySelectorAll('.filter').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter').forEach((b) => b.classList.toggle('active', b === btn));
      const want = btn.dataset.filter;
      items.forEach((a) => {
        // The known filter also keeps tests that another gate fails.
        const known = want === 'known' && a.dataset.known === 'true';
        if (a.dataset.status) a.classList.toggle('hidden', want !== 'all' && a.dataset.status !== want && !known);
      });
      document.querySelectorAll('.sb-group').forEach((g) => {
        let e = g.nextElementSibling;
        let any = false;
        while (e && !e.classList.contains('sb-group')) {
          any ||= !e.classList.contains('hidden');
          e = e.nextElementSibling;
        }
        g.classList.toggle('hidden', !any);
      });
      const shown = testItems();
      const listed = shown.some((a) => current && a.getAttribute('href') === `#${current.id}`);
      if (current?.dataset.page === undefined && !listed && shown.length) {
        location.hash = shown[0].getAttribute('href');
      }
    });
  });

  document.querySelectorAll('.tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      pickedMode = tab.dataset.mode;
      showMode(tab.closest('.test'), pickedMode);
    });
  });

  document.querySelectorAll('.more-problems').forEach((btn) => {
    btn.addEventListener('click', () => {
      btn.previousElementSibling.querySelectorAll('.extra').forEach((e) => e.classList.remove('hidden'));
      btn.remove();
    });
  });

  // One comparison: its image with overlays, and the inspector for the selected region.
  document.querySelectorAll('.mode[data-mode]').forEach((mode) => {
    const viewer = mode.querySelector('.viewer');
    const script = mode.querySelector('.mode-data');
    const data = script ? JSON.parse(script.textContent) : null;
    const problems = [...mode.querySelectorAll('.problem')];
    let selected = null;

    const views = viewer ? [...viewer.querySelectorAll('.view')] : [];
    const img = viewer?.querySelector('.stage img');
    let blinkTimer = null;
    const show = (i) => {
      if (!views[i]) return;
      viewer.dataset.view = String(i);
      img.src = views[i].dataset.src;
      img.alt = views[i].textContent;
      views.forEach((b, j) => b.classList.toggle('active', j === i));
    };
    const swap = () => show(viewer.dataset.view === '0' ? 1 : 0);
    mode.stopBlink = () => {
      clearInterval(blinkTimer);
      blinkTimer = null;
      viewer?.querySelector('.blink')?.classList.remove('active');
    };
    const blink = () => {
      const btn = viewer?.querySelector('.blink');
      if (!btn) return;
      if (blinkTimer) {
        mode.stopBlink();
      } else {
        btn.classList.add('active');
        blinkTimer = setInterval(swap, 500);
      }
    };
    mode.keys = { show, swap, blink };
    views.forEach((b, i) => b.addEventListener('click', () => {
      mode.stopBlink();
      show(i);
    }));
    viewer?.querySelector('.blink')?.addEventListener('click', blink);
    // Fetch every view once the first shows, so that swapping and blinking don't wait.
    img?.addEventListener('load', () => views.forEach((b) => {
      new Image().src = b.dataset.src;
    }), { once: true });

    // Filled in below when the mode has overlay data and an image.
    let inspect = () => {};
    const flipView = views.findIndex((b) => b.textContent === 'HDR-FLIP');
    const pick = (target) => {
      problems.forEach((p) => p.classList.toggle('active', p.dataset.target === target));
      if (target === 'flip') {
        if (flipView >= 0) {
        mode.stopBlink();
        show(flipView);
      }
      } else {
        inspect(target);
      }
    };
    mode.step = (dir) => {
      const shown = problems.filter((p) => !p.classList.contains('hidden'));
      const at = shown.findIndex((p) => p.classList.contains('active'));
      const next = shown[at + dir] ?? shown[dir > 0 ? 0 : shown.length - 1];
      if (next) pick(next.dataset.target);
    };
    problems.forEach((p) => {
      p.addEventListener('click', () => pick(p.dataset.target));
      p.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') pick(p.dataset.target);
      });
    });

    if (!data || !viewer) return;
    const [w, h] = data.extent;
    const byName = new Map(data.regions.map((r) => [r.name, r]));
    const tiles = data.regions.filter((r) => r.kind === 'tile');
    const named = data.regions.filter((r) => r.kind !== 'tile');
    const overlay = viewer.querySelector('.overlay');
    const sel = viewer.querySelector('.sel');
    const readout = viewer.querySelector('.readout');
    const inspector = mode.querySelector('.inspector');
    const place = (e, [x0, y0, x1, y1]) => {
      e.style.left = `${(x0 / w) * 100}%`;
      e.style.top = `${(y0 / h) * 100}%`;
      e.style.width = `${((x1 - x0) / w) * 100}%`;
      e.style.height = `${((y1 - y0) / h) * 100}%`;
    };
    const contains = (r, x, y) => x >= r.rect[0] && x < r.rect[2] && y >= r.rect[1] && y < r.rect[3];
    const overlaps = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
    const area = (r) => (r.rect[2] - r.rect[0]) * (r.rect[3] - r.rect[1]);
    const single = new Map((data.single_frame?.tiles ?? []).map((t) => [t.name, t]));

    // Overlays: what's drawn on the image, and which regions a click picks from.
    const layers = [];
    if (tiles.length) layers.push({ key: 'mean', label: 'region mean', pickFrom: tiles });
    if (single.size) layers.push({ key: 'single', label: 'single frame', pickFrom: tiles });
    if (named.length) layers.push({ key: 'named', label: 'named regions', pickFrom: named });
    layers.push({ key: 'none', label: 'none', pickFrom: tiles.length ? tiles : named });
    let layer = layers[0];
    const bar = viewer.querySelector('.overlays');
    bar.append(el('span', 'seg-label', 'overlay'));
    const layerButtons = layers.map((l) => {
      const b = el('button', 'layer', l.label);
      b.type = 'button';
      b.addEventListener('click', () => setLayer(l));
      bar.append(b);
      return b;
    });
    const legend = el('p', 'overlay-legend hidden', data.single_frame?.legend ?? '');
    bar.closest('.viewer-bar').after(legend);

    const draw = () => {
      overlay.replaceChildren();
      const cells = { mean: tiles, single: tiles, named }[layer.key] ?? [];
      for (const r of cells) {
        const s = layer.key === 'single' ? single.get(r.name) : null;
        if (layer.key === 'single' && !s) continue;
        const d = el('div', `cell ${layer.key === 'single' ? s.cls : r.state}${r.kind === 'tile' ? '' : ' named'}`);
        d.dataset.name = r.name;
        d.classList.toggle('on', r === selected);
        place(d, r.rect);
        if (layer.key === 'mean') d.style.background = r.heat;
        if (layer.key === 'single') d.style.background = s.tint;
        // Passing tiles stay unlabeled; hovering reads any tile.
        if (layer.key !== 'mean' || r.state !== 'pass') {
          d.append(el('span', null, layer.key === 'named' ? `${r.name} ${r.short}` : (s ?? r).short));
        }
        overlay.append(d);
      }
    };
    const setLayer = (l) => {
      layer = l;
      layerButtons.forEach((b, i) => b.classList.toggle('active', layers[i] === l));
      legend.classList.toggle('hidden', l.key !== 'single');
      draw();
    };

    const crop = (src, rect) => {
      // The region with half its size around it, inside the image.
      const [x0, y0, x1, y1] = rect;
      const mx = Math.max((x1 - x0) / 2, 4);
      const my = Math.max((y1 - y0) / 2, 4);
      const c = [Math.max(0, x0 - mx), Math.max(0, y0 - my), Math.min(w, x1 + mx), Math.min(h, y1 + my)];
      const [cw, ch] = [c[2] - c[0], c[3] - c[1]];
      const size = 170;
      const scale = size / Math.max(cw, ch);
      const box = el('div', 'crop');
      box.style.width = `${cw * scale}px`;
      box.style.height = `${ch * scale}px`;
      box.style.backgroundImage = `url("${src}")`;
      box.style.backgroundSize = `${w * scale}px ${h * scale}px`;
      box.style.backgroundPosition = `${-c[0] * scale}px ${-c[1] * scale}px`;
      const mark = el('div', 'crop-mark');
      mark.style.left = `${(x0 - c[0]) * scale}px`;
      mark.style.top = `${(y0 - c[1]) * scale}px`;
      mark.style.width = `${(x1 - x0) * scale}px`;
      mark.style.height = `${(y1 - y0) * scale}px`;
      box.append(mark);
      return box;
    };

    inspect = (name) => {
      const r = byName.get(name);
      if (!r) return;
      selected = r;
      if (r.kind === 'tile' && layer.key === 'named') setLayer(layers[0]);
      if (r.kind !== 'tile' && layer.key !== 'named') setLayer(layers.find((l) => l.key === 'named'));
      [...overlay.children].forEach((c) => c.classList.toggle('on', c.dataset.name === name));
      place(sel, r.rect);
      sel.classList.remove('hidden');
      if (!inspector) return;
      const head = el('div', 'insp-head');
      head.append(el('span', `badge ${r.state}`, r.status), el('h3', null, r.name));
      const crops = el('div', 'crops');
      views.forEach((b, i) => {
        const f = el('figure');
        const c = crop(b.dataset.src, r.rect);
        c.title = `Show ${b.textContent} above`;
        c.addEventListener('click', () => {
          mode.stopBlink();
          show(i);
        });
        f.append(c, el('figcaption', null, b.textContent));
        crops.append(f);
      });
      const facts = el('dl', 'facts');
      const fact = (k, v) => facts.append(el('dt', null, k), el('dd', null, v));
      fact(r.kind === 'color' ? 'Color difference' : 'Mean difference', `${r.value} ${r.noise}, limit ${r.limit}`);
      const s = single.get(r.name);
      if (s) fact('Single frame', s.detail);
      const near = data.regions.filter((o) => o !== r && o.kind !== 'tile' && overlaps(o.rect, r.rect)).map((o) => o.name);
      if (near.length) fact(r.kind === 'tile' ? 'Named regions here' : 'Overlaps', near.join(', '));
      fact('Pixels', `${r.rect[0]}–${r.rect[2]} × ${r.rect[1]}–${r.rect[3]}`);
      inspector.replaceChildren(head, crops, facts);
    };

    const at = (e) => {
      const b = img.getBoundingClientRect();
      const x = ((e.clientX - b.left) / b.width) * w;
      const y = ((e.clientY - b.top) / b.height) * h;
      return layer.pickFrom.filter((r) => contains(r, x, y)).sort((a, b2) => area(a) - area(b2))[0];
    };
    img.addEventListener('click', (e) => {
      const r = at(e);
      if (r) {
        problems.forEach((p) => p.classList.toggle('active', p.dataset.target === r.name));
        inspect(r.name);
      }
    });
    img.addEventListener('mousemove', (e) => {
      const r = at(e);
      const s = r && layer.key === 'single' ? single.get(r.name) : null;
      readout.textContent = r ? `${r.name}: ${s ? s.short : `${r.value} ${r.noise}`} (${s ? s.cls || 'single frame' : r.status})` : '';
    });
    img.addEventListener('mouseleave', () => {
      readout.textContent = '';
    });

    const first = problems.find((p) => p.dataset.target !== 'flip' && byName.has(p.dataset.target));
    const start = first?.dataset.target ?? data.select;
    const startRegion = start && byName.get(start);
    setLayer(startRegion && startRegion.kind !== 'tile' ? layers.find((l) => l.key === 'named') : layers[0]);
    mode.open = () => {
      // Opened once, when first shown, so that hidden tabs don't load their crops.
      mode.open = null;
      if (start) {
        problems.forEach((p) => p.classList.toggle('active', p.dataset.target === start));
        inspect(start);
      }
    };
  });

  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    // Space still opens a focused summary or reveals more problems; elsewhere it swaps views.
    if (e.key === ' ' && e.target.closest?.('summary, .more-problems')) return;
    if (e.key === 'j' || e.key === 'k') {
      const shown = testItems();
      const at = shown.findIndex((a) => current && a.getAttribute('href') === `#${current.id}`);
      const next = shown[at + (e.key === 'j' ? 1 : -1)] ?? (at < 0 ? shown[0] : null);
      if (next) location.hash = next.getAttribute('href');
      return;
    }
    const mode = activeMode();
    if (!mode?.keys) return;
    if (e.key === 'n' || e.key === 'p') {
      mode.step(e.key === 'n' ? 1 : -1);
    } else if (e.key === ' ' && mode.querySelector('.viewer')) {
      e.preventDefault();
      mode.stopBlink();
      mode.keys.swap();
    } else if (e.key === 'b') {
      mode.keys.blink();
    } else if (/^[1-9]$/.test(e.key)) {
      mode.stopBlink();
      mode.keys.show(Number(e.key) - 1);
    }
  });

  tests.forEach((t) => {
    t.hidden = true;
  });
  window.addEventListener('hashchange', route);
  route();
})();
