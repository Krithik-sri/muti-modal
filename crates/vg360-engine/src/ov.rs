//! One OpenVINO model (IR `.xml` + `.bin`, or an `.onnx` file read directly; NCHW f32), compiled for the CPU
//! with the latency hint — the notebook's `core.compile_model(m, "CPU", {"PERFORMANCE_HINT": "LATENCY"})`.
use openvino::{Core, DeviceType, ElementType, InferRequest, RwPropertyKey, Shape, Tensor};
use std::path::Path;

pub type Result<T> = std::result::Result<T, String>;

fn ov<E: std::fmt::Display>(e: E) -> String {
    format!("OpenVINO: {e}")
}

/// The most samples sent to OpenVINO in one inference request (see [`OvModel::infer`]).
pub const MAX_BATCH: usize = 64;

pub struct OvModel {
    request: InferRequest,
    _compiled: openvino::CompiledModel,
    _core: Core,
    /// (channels, height, width) of one input
    pub chw: (usize, usize, usize),
    input: Option<(usize, Tensor)>,
}

impl OvModel {
    /// `threads`: OpenVINO inference threads (None: OpenVINO decides).
    pub fn load(path: impl AsRef<Path>, chw: (usize, usize, usize), threads: Option<usize>) -> Result<OvModel> {
        let path = path.as_ref();
        let xml = path.to_str().ok_or("model path is not UTF-8")?;
        // ONNX carries its weights; OpenVINO reads it with an empty weights path
        let bin = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")) {
            String::new()
        } else {
            xml.trim_end_matches(".xml").to_string() + ".bin"
        };
        let mut core = Core::new().map_err(ov)?;
        let model = core.read_model_from_file(xml, &bin).map_err(|e| format!("{xml}: {}", ov(e)))?;
        let cpu = DeviceType::CPU;
        core.set_property(&cpu, &RwPropertyKey::HintPerformanceMode, "LATENCY").map_err(ov)?;
        if let Some(t) = threads {
            core.set_property(&cpu, &RwPropertyKey::InferenceNumThreads, &t.to_string()).map_err(ov)?;
        }
        let compiled = core.compile_model(&model, cpu).map_err(ov)?;
        let request = compiled.create_infer_request().map_err(ov)?;
        Ok(OvModel { request, _compiled: compiled, _core: core, chw, input: None })
    }

    /// `x`: `n` inputs, NCHW, f32. Returns the first output, flattened (n x per-sample).
    ///
    /// Runs in batches of at most [`MAX_BATCH`]: OpenVINO sizes every layer's activations for the whole
    /// batch, so one batch of all of a large frame's fire/smoke tiles (1395 at 1440x992: 411 MB in one
    /// layer) or of a crowded scene's PPE crops could fail to allocate and abort the process. The samples
    /// are independent, so the outputs are the same as one batch.
    pub fn infer(&mut self, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let (c, h, w) = self.chw;
        let per = c * h * w;
        if x.len() != n * per {
            return Err(format!("input has {} floats, expected {n} x {c} x {h} x {w}", x.len()));
        }
        let mut out = Vec::new();
        for chunk in x.chunks(MAX_BATCH * per.max(1)) {
            out.extend(self.infer_batch(chunk, chunk.len() / per.max(1))?);
        }
        Ok(out)
    }

    fn infer_batch(&mut self, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let (c, h, w) = self.chw;
        if n == 0 {
            return Ok(Vec::new());
        }
        if self.input.as_ref().map(|(k, _)| *k) != Some(n) {
            let shape = Shape::new(&[n as i64, c as i64, h as i64, w as i64]).map_err(ov)?;
            self.input = Some((n, Tensor::new(ElementType::F32, &shape).map_err(ov)?));
        }
        let (_, t) = self.input.as_mut().unwrap();
        t.get_data_mut::<f32>().map_err(ov)?.copy_from_slice(x);
        self.request.set_input_tensor(t).map_err(ov)?;
        self.request.infer().map_err(ov)?;
        let out = self.request.get_output_tensor().map_err(ov)?;
        Ok(out.get_data::<f32>().map_err(ov)?.to_vec())
    }
}
