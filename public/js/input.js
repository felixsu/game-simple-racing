/**
 * Human keyboard & pointer input controller.
 * Maps Arrow keys, WASD, and clickable/touchable HUD control pads to `{ accelerate, brake, turnLeft, turnRight }`.
 */

const KEY_TO_CONTROL = Object.freeze({
  ArrowUp: 'accelerate',
  KeyW: 'accelerate',
  ArrowDown: 'brake',
  KeyS: 'brake',
  ArrowLeft: 'turnLeft',
  KeyA: 'turnLeft',
  ArrowRight: 'turnRight',
  KeyD: 'turnRight',
});

export class InputController {
  constructor({ onReset, onToggleSensors } = {}) {
    this.keyControls = {
      accelerate: false,
      brake: false,
      turnLeft: false,
      turnRight: false,
    };
    this.pointerControls = {
      accelerate: false,
      brake: false,
      turnLeft: false,
      turnRight: false,
    };
    this.onReset = onReset;
    this.onToggleSensors = onToggleSensors;
    this.padElements = new Map();

    this._handleKeyDown = this._handleKeyDown.bind(this);
    this._handleKeyUp = this._handleKeyUp.bind(this);
    this._clearAll = this._clearAll.bind(this);
  }

  attach(doc = document, win = window) {
    win.addEventListener('keydown', this._handleKeyDown);
    win.addEventListener('keyup', this._handleKeyUp);
    win.addEventListener('blur', this._clearAll);

    const pads = doc.querySelectorAll('[data-control]');
    for (const pad of pads) {
      const controlName = pad.getAttribute('data-control');
      if (!controlName) continue;
      this.padElements.set(controlName, pad);

      const activate = (e) => {
        e.preventDefault();
        this.pointerControls[controlName] = true;
        this._syncPadClasses();
      };
      const deactivate = () => {
        this.pointerControls[controlName] = false;
        this._syncPadClasses();
      };

      pad.addEventListener('pointerdown', activate);
      pad.addEventListener('pointerup', deactivate);
      pad.addEventListener('pointerleave', deactivate);
      pad.addEventListener('pointercancel', deactivate);
    }
  }

  _handleKeyDown(event) {
    // Ignore shortcuts when user is interacting with a select dropdown
    const tag = event.target && event.target.tagName;
    if (tag === 'SELECT' || tag === 'INPUT' || tag === 'TEXTAREA') {
      return;
    }

    if (event.code === 'KeyR' && !event.repeat && !event.metaKey && !event.ctrlKey) {
      event.preventDefault();
      if (this.onReset) this.onReset();
      return;
    }

    if (event.code === 'KeyV' && !event.repeat && !event.metaKey && !event.ctrlKey) {
      event.preventDefault();
      if (this.onToggleSensors) this.onToggleSensors();
      return;
    }

    const mapped = KEY_TO_CONTROL[event.code];
    if (mapped) {
      event.preventDefault();
      this.keyControls[mapped] = true;
      this._syncPadClasses();
    }
  }

  _handleKeyUp(event) {
    const mapped = KEY_TO_CONTROL[event.code];
    if (mapped) {
      this.keyControls[mapped] = false;
      this._syncPadClasses();
    }
  }

  _clearAll() {
    for (const key of Object.keys(this.keyControls)) {
      this.keyControls[key] = false;
      this.pointerControls[key] = false;
    }
    this._syncPadClasses();
  }

  _syncPadClasses() {
    const state = this.getControls();
    for (const [name, el] of this.padElements.entries()) {
      el.classList.toggle('is-active', Boolean(state[name]));
    }
  }

  getControls() {
    return {
      accelerate: this.keyControls.accelerate || this.pointerControls.accelerate,
      brake: this.keyControls.brake || this.pointerControls.brake,
      turnLeft: this.keyControls.turnLeft || this.pointerControls.turnLeft,
      turnRight: this.keyControls.turnRight || this.pointerControls.turnRight,
    };
  }
}
