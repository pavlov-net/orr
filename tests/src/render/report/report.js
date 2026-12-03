(() => {
  document.querySelectorAll('.filter').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const want = btn.dataset.filter;
      document.querySelectorAll('.card, .idx-pill').forEach((el) => {
        const known = want === 'known' && el.dataset.known === 'true';
        el.classList.toggle('hidden', want !== 'all' && el.dataset.status !== want && !known);
      });
    });
  });

  document.querySelectorAll('.collapse-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const card = btn.closest('.card');
      const collapsed = card.classList.toggle('collapsed');
      btn.textContent = collapsed ? 'expand' : 'collapse';
      btn.setAttribute('aria-expanded', String(!collapsed));
    });
  });

  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lb-img');
  const lbCap = document.getElementById('lb-cap');
  if (lb && lbImg && lbCap) {
    document.querySelectorAll('img.zoomable').forEach((img) => {
      img.addEventListener('click', () => {
        lbImg.src = img.src;
        lbImg.alt = img.alt;
        const cardTitle = img.closest('.card')?.querySelector('h3')?.textContent ?? '';
        const modeTitle = img.closest('.mode')?.querySelector('.mode-head strong')?.textContent ?? '';
        lbCap.textContent = [cardTitle, modeTitle, img.alt].filter(Boolean).join(' — ');
        lb.classList.remove('hidden');
      });
    });
    lb.addEventListener('click', () => lb.classList.add('hidden'));
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') lb.classList.add('hidden');
    });
  }

  document.querySelectorAll('.mode').forEach((mode) => {
    const fb = mode.querySelector('.flipbook');
    if (!fb) return;

    const img = fb.querySelector('.fb-img');
    const btns = fb.querySelectorAll('.fb-btn');
    const blinkBtn = fb.querySelector('.fb-blink');
    const gridBtn = fb.querySelector('.fb-grid-toggle');
    const overlay = fb.querySelector('.fb-overlay');
    const hoverRect = overlay ? overlay.querySelector('.ov-hover') : null;
    let timer = null;

    const show = (which) => {
      fb.dataset.showing = which;
      img.src = which === 'ref' ? fb.dataset.ref : fb.dataset.orr;
      btns.forEach((b) => b.classList.toggle('active', b.dataset.show === which));
    };

    const toggle = () => show(fb.dataset.showing === 'ref' ? 'orr' : 'ref');

    btns.forEach((b) =>
      b.addEventListener('click', () => {
        if (timer) {
          clearInterval(timer);
          timer = null;
          blinkBtn.classList.remove('active');
        }
        show(b.dataset.show);
      }),
    );
    img.addEventListener('click', toggle);
    blinkBtn.addEventListener('click', () => {
      if (timer) {
        clearInterval(timer);
        timer = null;
        blinkBtn.classList.remove('active');
      } else {
        blinkBtn.classList.add('active');
        timer = setInterval(toggle, 500);
      }
    });
    if (gridBtn && overlay) {
      gridBtn.addEventListener('click', () => {
        const on = !gridBtn.classList.contains('active');
        gridBtn.classList.toggle('active', on);
        overlay.classList.toggle('hidden', !on);
      });
    }
    if (hoverRect) {
      mode.querySelectorAll('[data-tile]').forEach((el) => {
        el.addEventListener('mouseenter', () => {
          const [x, y] = el.dataset.tile.split(',');
          hoverRect.setAttribute('x', x);
          hoverRect.setAttribute('y', y);
          hoverRect.setAttribute('visibility', 'visible');
        });
        el.addEventListener('mouseleave', () => {
          hoverRect.setAttribute('visibility', 'hidden');
        });
      });
    }
  });
})();
