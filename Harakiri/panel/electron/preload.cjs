const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('hp', {
  pick: (p) => ipcRenderer.send('pick-port', p),
  cancel: () => ipcRenderer.send('port-cancel'),
  onStatus: (cb) => ipcRenderer.on('status', (_e, t) => cb(t)),
});
