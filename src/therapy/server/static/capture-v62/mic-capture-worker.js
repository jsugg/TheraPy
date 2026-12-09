/* capture-v62. The capture worker: a host for the capture core. */
import {createCaptureCore} from "./capture-core.js";

const core = createCaptureCore({post: (message, transfer) => self.postMessage(message, transfer), host: "worker"});
self.onmessage = ({data}) => core.receive(data);
self.onmessageerror = () => core.fault("message_error");
