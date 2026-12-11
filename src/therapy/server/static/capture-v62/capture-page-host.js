/* capture-v62. The capture core on the page, behind the Worker interface the session uses.
 *
 * For a browser that cannot run the capture worker: module workers it lacks (Firefox before
 * 114), a worker script that fails to load (a failed fetch, an offline start, a worker-src
 * policy), or a worker that never reports ready. The same core runs here, on the page thread.
 * Messages are delivered in later tasks, as a worker's are.
 */
import {createCaptureCore} from "./capture-core.js";

export class PageCaptureWorker extends EventTarget {
  #core;
  #closed = false;

  constructor() {
    super();
    this.#core = createCaptureCore({host: "page", post: data => {
      setTimeout(() => {
        if (!this.#closed) this.dispatchEvent(new MessageEvent("message", {data}));
      }, 0);
    }});
  }

  postMessage(data) {
    if (this.#closed) return;
    setTimeout(() => {
      if (!this.#closed) this.#core.receive(data);
    }, 0);
  }

  terminate() {
    this.#closed = true;
  }
}
