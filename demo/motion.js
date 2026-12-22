// Upper-body projections and ball centres sampled every 40 ms from the same
// 2.16 s slice of the IG MuJoCo run. Each sheet holds six poses per row.
(() => {
  const recording = {"start":8.56,"step":0.04,"columns":6,"count":54,"offset":[56,232],"size":816,"radius":33.87,"balls":[[[216.2,128.7],[261.8,429.3],[494.3,664.3]],[[200.1,163.2],[279.4,335.1],[465.8,660.4]],[[184.0,212.4],[297.0,255.6],[431.5,663.1]],[[167.9,276.2],[314.6,190.6],[399.2,671.3]],[[151.7,354.5],[332.2,140.2],[384.2,675.0]],[[135.6,447.5],[349.9,104.4],[381.1,675.4]],[[119.5,555.0],[367.5,83.1],[388.4,675.2]],[[120.1,601.0],[385.1,76.5],[389.9,677.2]],[[122.7,603.4],[402.7,84.4],[384.9,637.5]],[[127.8,603.9],[420.3,107.0],[371.8,537.4]],[[146.3,602.6],[437.9,144.1],[357.2,438.5]],[[178.0,600.0],[455.5,195.8],[342.7,354.1]],[[212.2,598.2],[473.1,262.1],[328.2,284.2]],[[231.5,596.6],[490.7,343.0],[313.6,229.0]],[[237.6,595.9],[508.3,438.4],[299.1,188.4]],[[235.3,597.0],[525.9,548.5],[284.6,162.3]],[[236.8,585.6],[533.8,648.3],[270.0,150.9]],[[247.8,510.6],[502.8,663.3],[255.5,154.0]],[[264.4,407.0],[489.1,665.0],[241.0,171.7]],[[280.9,317.9],[476.4,671.2],[226.4,204.0]],[[297.5,243.4],[444.2,674.5],[211.9,250.9]],[[314.0,183.5],[410.9,676.3],[197.4,312.3]],[[330.6,138.2],[392.6,676.6],[182.8,388.4]],[[347.1,107.5],[387.8,676.5],[168.3,479.0]],[[362.9,91.8],[389.9,677.3],[154.5,578.7]],[[379.4,89.5],[388.7,667.5],[152.0,598.1]],[[396.0,101.8],[379.1,593.4],[135.4,599.2]],[[412.5,128.7],[363.7,484.0],[118.8,602.3]],[[429.1,170.2],[348.3,388.8],[123.7,599.9]],[[445.6,226.3],[332.8,308.1],[143.4,598.0]],[[462.2,296.9],[317.4,242.1],[176.5,595.3]],[[478.8,382.2],[302.0,190.6],[214.5,597.2]],[[495.3,482.0],[286.5,153.7],[233.1,595.9]],[[511.9,596.4],[271.1,131.4],[238.2,595.3]],[[515.7,669.1],[255.6,123.7],[236.5,588.0]],[[501.3,668.0],[240.2,130.6],[246.5,520.4]],[[497.2,667.0],[224.7,152.0],[262.8,418.7]],[[477.8,667.7],[209.3,188.1],[279.1,330.9]],[[445.1,669.8],[193.8,238.7],[295.4,257.7]],[[410.9,674.8],[178.4,303.9],[311.8,199.2]],[[392.7,676.2],[163.0,383.8],[328.1,155.2]],[[387.7,676.4],[147.5,478.2],[344.5,125.8]],[[390.1,677.2],[132.1,587.1],[360.8,111.0]],[[388.6,667.3],[150.2,595.1],[377.2,110.7]],[[378.2,591.5],[136.0,597.8],[393.5,125.1]],[[362.2,480.6],[123.8,603.8],[409.9,154.0]],[[346.1,384.0],[134.3,602.7],[426.2,197.6]],[[330.1,302.1],[158.7,600.7],[442.6,255.7]],[[314.0,234.7],[194.8,598.0],[458.9,328.4]],[[298.0,182.0],[223.8,597.6],[475.3,415.7]],[[281.9,143.8],[236.3,596.0],[491.6,517.6]],[[265.8,120.2],[236.1,596.0],[507.9,634.0]],[[249.8,111.2],[236.4,588.1],[496.7,664.1]],[[233.7,116.7],[246.3,521.2],[497.0,664.5]]]};
  const panel = document.querySelector('#motion');
  const canvas = panel.querySelector('canvas');
  const context = canvas.getContext('2d');
  const slider = panel.querySelector('input');
  const clock = panel.querySelector('output');
  const toggle = panel.querySelector('button');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const { start, step, columns, count, offset, size, radius, balls } = recording;
  const inks = ['g1-ink.webp', 'g1-loop.webp'].map(file => {
    const img = new Image();
    img.src = file;
    return img;
  });
  const red = '#fa461d';
  const ms = step * 1000 / .4;
  let frame = 4;
  let playing = !motion.matches;
  let timer, visible = true;

  function circle(x, y, radius) {
    context.beginPath();
    context.arc(x, y, radius, 0, 2 * Math.PI);
  }

  function render(i) {
    frame = i;
    context.clearRect(0, 0, size, size);
    context.save();
    // Faint dotted paths are two consecutive throws of the same ball.
    context.setLineDash([3, 7]);
    context.lineWidth = 1.75;
    context.strokeStyle = '#152c5d8a';
    context.beginPath();
    for (let k = 0; k < count; ++k) {
      const [x, y] = balls[k][0];
      if (k === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    }
    context.closePath();
    context.stroke();
    context.restore();

    const sprite = inks[i < 30 ? 0 : 1];
    const j = i % 30;
    const w = sprite.naturalWidth / columns;
    const h = sprite.naturalHeight / (i < 30 ? 5 : 4);
    context.drawImage(sprite, j % columns * w, Math.floor(j / columns) * h, w, h, ...offset, w, h);
    context.lineWidth = 1.8;
    // Outline the previous sampled positions. The three printed balls share a single ink.
    for (let k = 6; k > 0; k--) {
      context.strokeStyle = red;
      context.globalAlpha = (7 - k) * .125;
      for (const [x, y] of balls[(i - k + count) % count]) {
        circle(x, y, radius);
        context.stroke();
      }
    }
    context.globalAlpha = 1;
    context.fillStyle = red;
    for (const [x, y] of balls[i]) {
      circle(x, y, radius);
      context.fill();
    }
    const time = (start + i * step).toFixed(2);
    slider.value = time;
    clock.textContent = time.padStart(5, '0') + ' s';
  }

  function sync() {
    clearInterval(timer);
    toggle.setAttribute('aria-pressed', String(playing));
    const labels = toggle.querySelectorAll('[lang]');
    labels[0].textContent = playing ? 'Pause' : 'Play';
    labels[1].textContent = playing ? '暂停' : '播放';
    if (playing && visible && !document.hidden && !document.querySelector('#cinema').open) {
      const origin = performance.now() - frame * ms;
      timer = setInterval(() => render(Math.round((performance.now() - origin) / ms) % count), ms);
    }
  }
  Promise.all(inks.map(img => img.decode())).then(() => {
    render(frame);
    panel.classList.add('ready');
    toggle.addEventListener('click', () => { playing = !playing; sync(); });
    slider.addEventListener('input', () => {
      playing = false;
      sync();
      render(Math.round((Number(slider.value) - start) / step));
    });
    motion.addEventListener('change', () => { playing = !motion.matches; sync(); });
    document.addEventListener('visibilitychange', sync);
    const screen = document.querySelector('#cinema');
    new MutationObserver(sync).observe(screen, {attributes:true, attributeFilter:['open']});
    new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; sync(); }).observe(panel);
    sync();
  }).catch(() => { /* The original video still remains visible without the ink plates. */ });
})();
