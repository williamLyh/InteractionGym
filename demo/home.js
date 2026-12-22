// Chapter links select a time in the same file. The raw MP4 links still work without JS.
(() => {
  const dialog = document.querySelector('#cinema');
  const video = document.querySelector('#film');
  const links = [...document.querySelectorAll('a[data-film]')];
  const jumps = dialog.querySelector('.jumps');
  const active = () => links.find(link => link.dataset.film === location.hash.slice(1));
  const time = link => Number(link.dataset.time);
  let pending, current, returnURL;

  function highlight(link) {
    if (current === link) return;
    current = link;
    for (const button of jumps.children) {
      button.setAttribute('aria-current', String(button.dataset.film === link.dataset.film));
    }
  }
  function setStart() {
    if (!pending) return;
    video.currentTime = time(pending);
    pending = undefined;
  }
  function openFilm(link, play) {
    if (!dialog.open) {
      returnURL = active() ? location.pathname + location.search : location.href;
      dialog.dispatchEvent(new Event('opening'));
      dialog.showModal();
    }
    highlight(link);
    pending = link;
    if (video.readyState >= 1) setStart();
    else if (video.preload === 'none') {
      video.preload = 'metadata';
      video.load();
    }
    if (play) {
      history.replaceState(null, '', '#' + link.dataset.film);
      // If the browser blocks playback, leave the native controls available.
      video.play().catch(() => {});
    }
  }
  video.addEventListener('loadedmetadata', setStart);
  video.addEventListener('timeupdate', () => {
    if (!pending && dialog.open) highlight(links.filter(link => time(link) <= video.currentTime + .01).pop());
  });
  for (const link of links) {
    const button = document.createElement('button');
    button.dataset.film = link.dataset.film;
    button.innerHTML = link.querySelector('strong')?.innerHTML ||
      '<span lang="en">From start</span><span lang="zh">从头播放</span>';
    button.addEventListener('click', () => openFilm(link, true));
    jumps.append(button);
    link.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || !dialog.showModal) return;
      event.preventDefault();
      openFilm(link, true);
    });
  }
  dialog.addEventListener('close', () => {
    video.pause();
    pending = undefined;
    if (active()) history.replaceState(null, '', returnURL);
  });
  dialog.querySelector('#close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
  function fromAddress() {
    if (active() && dialog.showModal) openFilm(active(), false);
    else if (dialog.open) dialog.close();
  }
  window.addEventListener('hashchange', fromAddress);
  fromAddress();

  // The bar boundaries come from turns[].{start_time,end_time} in the two minimal runs.
  const timing = document.querySelector('.timing');
  const switches = timing.querySelectorAll('[data-policy]');
  for (const button of switches) {
    button.addEventListener('click', () => {
      timing.classList.toggle('continue', button.dataset.policy === 'continue');
      for (const item of switches) item.setAttribute('aria-pressed', String(item === button));
    });
  }
})();

// The original GIFs loop. Keep the full, static timeline available for reading
// and load an animation only when its example is on screen.
(() => {
  const section = document.getElementById('synthesis');
  const sheet = section.querySelector('.synthesis-sheet');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const replay = document.getElementById('replay-synthesis');
  const still = document.getElementById('still-synthesis');
  const open = document.getElementById('open-synthesis');
  const examples = [...section.querySelectorAll('[data-anchor]')].map(button => {
    const link = document.getElementById(button.getAttribute('aria-controls'));
    const image = link.querySelector('img');
    const note = document.getElementById(link.getAttribute('aria-describedby'));
    return {button, link, image, note, overview: image.src, animation: link.href};
  });
  let selected;
  let staticView = motion.matches;
  let visible = !('IntersectionObserver' in window);

  function render(restart = false) {
    still.dataset.static = String(staticView);
    replay.hidden = staticView;
    for (const example of examples) {
      const {button, link, image, note, overview, animation} = example;
      const active = example === selected;
      button.setAttribute('aria-pressed', String(active));
      link.hidden = note.hidden = !active;
      link.href = staticView ? overview : animation;
      const animate = active && visible && !staticView;
      const src = animate ? animation : overview;
      if (image.src !== src || (animate && restart)) image.src = src;
    }
    open.href = selected.animation;
  }
  function fromAddress() {
    selected = examples.find(e => '#' + e.button.dataset.anchor === location.hash) || examples[0];
    render();
  }
  for (const example of examples) {
    example.button.addEventListener('click', () => {
      history.replaceState(null, '', '#' + example.button.dataset.anchor);
      fromAddress();
    });
    example.image.addEventListener('error', () => {
      if (example.image.src === example.animation) example.image.src = example.overview;
    });
  }
  replay.addEventListener('click', () => render(true));
  still.addEventListener('click', () => { staticView = !staticView; render(); });
  motion.addEventListener('change', () => { staticView = motion.matches; render(); });
  window.addEventListener('hashchange', () => {
    if (examples.some(e => '#' + e.button.dataset.anchor === location.hash)) fromAddress();
  });
  fromAddress();
  if (!visible) {
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      render();
    }).observe(sheet);
  }
})();
