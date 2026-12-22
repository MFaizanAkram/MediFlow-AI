// Keep the Python event loop off the main thread.
let runtime;
async function boot() {
  const indexURL = 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
  importScripts(indexURL+'pyodide.js');
  const py = await loadPyodide({indexURL});
  const get = async name => {
    const r = await fetch(name);
    if (!r.ok) throw Error(name);
    return r.text();
  };
  const [sources, weights, code] = await Promise.all([
    get('modules.json'), get('model.json'), get('engine.py'), py.loadPackage('numpy')
  ]);
  for (const [f,src] of Object.entries(JSON.parse(sources))) {
    if (f.includes('/')) py.FS.mkdirTree(py.FS.cwd()+"/"+f.split('/')[0]);
    py.FS.writeFile(f,src);
  }
  py.globals.set('raw_data', weights);
  py.runPython(code+'\ndata=json.loads(raw_data)');
  return py;
}
onmessage = async ({data}) => {
  try {
    const py = await (runtime ||= boot());
    for (const k of ['scenario','policy','seed']) py.globals.set(k, data[k]);
    postMessage({result:JSON.parse(py.runPython('custom_run(data,scenario,policy,seed)'))});
  } catch (err) {
    console.error(String(err),err.errno,err.stack);
    postMessage({error:true});
  }
};

