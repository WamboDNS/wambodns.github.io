// Living screen print: re-inks an image in the theme's --art-ink and lets it develop and erode.
// <div class="art" data-src="/art/adversarial.jpg" data-focus="0.5"></div>
//
// - the print develops in clumps on load
// - scrolling away erodes the print
// - switching theme re-inks it patch by patch
(() => {
  const el = document.querySelector('.art[data-src]');
  if (!el) return;

  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const root = document.documentElement;

  function hex(c) {
    const m = c.trim().replace('#', '');
    const n = parseInt(m.length === 3 ? m.replace(/./g, x => x + x) : m, 16);
    return [n >> 16 & 255, n >> 8 & 255, n & 255];
  }

  function theme() {
    const s = getComputedStyle(root);
    return {
      ink: hex(s.getPropertyValue('--art-ink')),
      tone: s.getPropertyValue('--art-mode').trim() === 'tone' ? 1 : 0,
    };
  }

  const easeOut = t => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);

  const img = new Image();
  img.onload = () => start(img);
  img.src = el.dataset.src;

  function start(img) {
    const focus = parseFloat(el.dataset.focus || '0.5');
    const glCanvas = document.createElement('canvas');
    el.append(glCanvas);
    const gl = glCanvas.getContext('webgl', { premultipliedAlpha: true, alpha: true, antialias: false });
    if (!gl) return fallback(img, glCanvas, focus);

    // ---------------------------------------------------------------
    // WebGL print
    // ---------------------------------------------------------------
    const vs = `
      attribute vec2 p;
      varying vec2 v;
      void main() { v = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }`;
    const fs = `
      precision highp float;
      varying vec2 v;
      uniform sampler2D img;
      uniform vec2 res;
      uniform vec4 crop;
      uniform vec3 ink0, ink1;
      uniform float tone0, tone1, mixT, reveal, time, cell;

      float hash(vec2 p) {
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
      }
      float vnoise(vec2 p) {
        vec2 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
                   mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
      }

      void main() {
        vec2 s = vec2(v.x, 1.0 - v.y);
        vec2 px = floor(s * res / cell);
        float n = hash(px), n2 = hash(px + 17.3), n3 = hash(px + 5.1);
        vec2 asp = vec2(res.x / res.y, 1.0);

        float lum = dot(texture2D(img, crop.xy + s * crop.zw).rgb, vec3(0.299, 0.587, 0.114));
        float hard = step(lum + (n - 0.5) * 0.18, 0.55) * (0.88 + n2 * 0.12);
        float soft = smoothstep(0.0, 1.0, clamp((0.88 - lum) / 0.5, 0.0, 1.0));

        // ink dissolves into the page toward the left, right and bottom edges
        float edge = smoothstep(0.0, 1.0, min(min(s.x / 0.07, (1.0 - s.x) / 0.07), (1.0 - s.y) / 0.1));

        // clumpy print pattern shared by the reveal and the theme swap
        float m = 0.55 * vnoise(s * asp * 9.0) + 0.3 * vnoise(s * asp * 40.0) + 0.15 * n;
        float shown = step(m, reveal * 1.02);
        float swapped = step(m, mixT * 1.02);

        float a = mix(mix(hard, soft, tone0), mix(hard, soft, tone1), swapped) * step(n3, edge) * shown;
        vec3 col = mix(ink0, ink1, swapped);
        gl_FragColor = vec4(col * a, a);
      }`;

    function compile(type, src) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      return sh;
    }
    let prog;
    try {
      prog = gl.createProgram();
      gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs));
      gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    } catch (e) {
      return fallback(img, glCanvas, focus);
    }
    gl.useProgram(prog);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'p');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);

    const U = {};
    ['res', 'crop', 'ink0', 'ink1', 'tone0', 'tone1', 'mixT', 'reveal', 'time', 'cell']
      .forEach(k => { U[k] = gl.getUniformLocation(prog, k); });

    // ---------------------------------------------------------------
    // State
    // ---------------------------------------------------------------
    let W = 0, H = 0, dpr = 1, crop = [0, 0, 1, 1];
    let current = theme(), previous = current, swapStart = -1;
    const loadStart = performance.now();
    let erosion = 0;
    let visible = true;

    function resize() {
      const rect = el.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      W = rect.width; H = rect.height;
      glCanvas.width = Math.round(W * dpr);
      glCanvas.height = Math.round(H * dpr);
      gl.viewport(0, 0, glCanvas.width, glCanvas.height);
      const scale = Math.max(W / img.width, H / img.height);
      const sw = W / scale / img.width, sh = H / scale / img.height;
      crop = [(1 - sw) / 2, (1 - sh) * focus, sw, sh];
    }

    new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(el);
    let resizeTimer;
    window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(resize, 150); });
    new MutationObserver(() => {
      previous = current;
      current = theme();
      swapStart = performance.now();
      if (reduceMotion) draw(performance.now());
    }).observe(root, { attributes: true, attributeFilter: ['data-theme'] });

    // ---------------------------------------------------------------
    // Frame
    // ---------------------------------------------------------------
    function draw(now) {
      const reveal = reduceMotion ? 1 : Math.min(easeOut((now - loadStart) / 1800), 1 - erosion);
      let mixT = 1;
      if (swapStart >= 0 && !reduceMotion) {
        mixT = easeOut((now - swapStart) / 1300);
        if (mixT >= 1) swapStart = -1;
      }
      const from = swapStart >= 0 ? previous : current;

      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform2f(U.res, glCanvas.width, glCanvas.height);
      gl.uniform4fv(U.crop, crop);
      gl.uniform3fv(U.ink0, from.ink.map(v => v / 255));
      gl.uniform3fv(U.ink1, current.ink.map(v => v / 255));
      gl.uniform1f(U.tone0, from.tone);
      gl.uniform1f(U.tone1, current.tone);
      gl.uniform1f(U.mixT, swapStart >= 0 ? mixT : 1);
      gl.uniform1f(U.reveal, reveal);
      gl.uniform1f(U.time, now / 1000);
      gl.uniform1f(U.cell, dpr);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    function loop(now) {
      requestAnimationFrame(loop);
      // scroll erosion: the print blows away as it leaves the screen
      const rect = el.getBoundingClientRect();
      erosion = Math.min(1, Math.max(0, -rect.top / (rect.height * 0.9)));
      if (visible) draw(now);
    }

    resize();
    if (reduceMotion) draw(performance.now());
    else requestAnimationFrame(loop);
  }

  // Static print for browsers without WebGL
  function fallback(img, canvas, focus) {
    const render = () => {
      const rect = el.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = Math.round(rect.width * dpr), H = Math.round(rect.height * dpr);
      canvas.width = W; canvas.height = H;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      const scale = Math.max(W / img.width, H / img.height);
      const sw = W / scale, sh = H / scale;
      ctx.drawImage(img, (img.width - sw) / 2, (img.height - sh) * focus, sw, sh, 0, 0, W, H);
      const { ink, tone } = theme();
      const data = ctx.getImageData(0, 0, W, H);
      const d = data.data;
      for (let i = 0; i < d.length; i += 4) {
        const lum = (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) / 255;
        const a = tone ? Math.min(1, Math.max(0, (0.88 - lum) / 0.5)) : (lum < 0.55 ? 1 : 0);
        d[i] = ink[0]; d[i + 1] = ink[1]; d[i + 2] = ink[2]; d[i + 3] = a * 255;
      }
      ctx.putImageData(data, 0, 0);
    };
    render();
    window.addEventListener('resize', render);
    new MutationObserver(render).observe(root, { attributes: true, attributeFilter: ['data-theme'] });
  }
})();
