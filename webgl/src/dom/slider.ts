
// AsyGL -- animation slider (DOM)

import {
  playbackDirection,
  playbackTime,
  maxDuration,
  setPlaybackDirection,
  setPlaybackTime,
  setLastTimestamp,
  setActiveAnimation,
  setAnimationPaused,
  animate,
} from "../core/animate";

export let slider: HTMLInputElement;
export let activeSlider = false;

let maxDurationInv;

export function initSlider() {
  activeSlider = true;
  setPlaybackDirection(null);
  const p = document;
  slider = p.createElement("input");
  maxDurationInv = 1 / maxDuration;

  slider.type = "range";
  slider.min = "0";
  slider.max = "1";
  slider.step = "0.001";
  slider.value = (playbackTime * maxDurationInv).toString();

  slider.className = "slider";
  slider.style.position = "fixed";
  slider.onkeydown = () => {
    return false;
  };

  slider.oninput = () => {
    const value = parseFloat(slider.value);
    setPlaybackTime(maxDuration * value);
    document.asy.autoplay = false;
    setPlaybackDirection(null);
    setAnimationPaused(true);
    setActiveAnimation(false);
    setLastTimestamp(null);
    requestAnimationFrame(animate);
  };
  slider.onchange = () => {
    setAnimationPaused(false);
    setActiveAnimation(false);
    if (document.asy.autoplay && playbackTime < maxDuration) {
      setPlaybackDirection("forward");
    } else {
      setPlaybackDirection(null);
    }
    setLastTimestamp(null);
  };

  p.body.prepend(slider);
}

export function deleteSlider() {
  slider.remove();
  setPlaybackDirection(null);
  activeSlider = false;
  setActiveAnimation(false);
  setAnimationPaused(false);
}

