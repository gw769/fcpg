// Videos run only while they are on screen; the two teaser videos are kept side by side in time.
const videos = [...document.querySelectorAll("video")];
if (!matchMedia("(prefers-reduced-motion: reduce)").matches && "IntersectionObserver" in window) {
  const play = v => v.play().then(() => v.removeAttribute("controls")).catch(() => v.setAttribute("controls", ""));
  const watch = new IntersectionObserver(seen => seen.forEach(e => e.isIntersecting ? play(e.target) : e.target.pause()), { threshold: 0.2 });
  videos.forEach(v => watch.observe(v));
  const [left, right] = document.querySelectorAll(".pair video");
  left.addEventListener("timeupdate", () => {
    if (!right.paused && Math.abs(left.currentTime - right.currentTime) > 0.12) right.currentTime = left.currentTime;
  });
}
