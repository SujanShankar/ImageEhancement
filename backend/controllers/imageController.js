// backend/controllers/imageController.js
const path = require("path");
const { spawn } = require("child_process");
const fs = require("fs");
const mime = require("mime-types");
const axios = require('axios');
const FormData = require('form-data');

const uploadsDir = path.join(__dirname, "..", "uploads");
const outputsDir = path.join(__dirname, "..", "outputs");

// Ensure dirs exist
if (!fs.existsSync(uploadsDir)) fs.mkdirSync(uploadsDir, { recursive: true });
if (!fs.existsSync(outputsDir)) fs.mkdirSync(outputsDir, { recursive: true });

exports.processImage = async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ ok: false, error: "No image provided" });
    }

    const {
      pipeline = "auto",
      model = "realesrgan",
      scale = 4
    } = req.body;

    const inputPath = req.file.path;
    const ext = path.extname(inputPath) || ".png";
    const outputName = `${path.basename(inputPath, ext)}__${pipeline}_${model}_${scale}x_${Date.now()}${ext}`;
    const outputPath = path.join(outputsDir, outputName);

    // Build Python command
    const pyFile = path.join(__dirname, "..", "ml", "ml_entry.py");
    const args = [
      pyFile,
      "--task", pipeline,
      "--model", model,
      "--input", inputPath,
      "--output", outputPath,
      "--scale", String(scale),
      "--weights", path.join(__dirname, "..", "assets", "weights"),
    ];

    const pythonExec = process.env.PYTHON || "python";

    const py = spawn(pythonExec, args, { cwd: path.join(__dirname, "..", "ml") });

    let pyOut = "", pyErr = "";
    py.stdout.on("data", d => pyOut += d.toString());
    py.stderr.on("data", d => pyErr += d.toString());

    py.on("close", (code) => {
      if (code === 0) {
        let msg = "Processed successfully";
        try {
          const j = JSON.parse(pyOut || "{}");
          if (j.message) msg = j.message;
        } catch {}
        return res.json({
          ok: true,
          message: msg,
          file: {
            original: `/uploads/${path.basename(inputPath)}`,
            output: `/outputs/${outputName}`,
            name: outputName,
            mime: mime.lookup(ext) || "image/png"
          }
        });
      } else {
        console.error("PY-ERR:", pyErr);
        return res.status(500).json({ ok: false, error: pyErr || "ML pipeline failed" });
      }
    });
  } catch (err) {
    console.error(err);
    return res.status(500).json({ ok: false, error: "Processing failed" });
  }
};

exports.processImageWithPython = async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No file uploaded' });
    }

    const form = new FormData();
    form.append('file', fs.createReadStream(req.file.path));
    form.append('pipeline', req.body.pipeline || 'auto');
    form.append('model', req.body.model || 'Real-ESRGAN');
    form.append('scale', req.body.scale || 4);

    const response = await axios.post('http://localhost:5001/upload', form, {
      headers: form.getHeaders(),
      maxContentLength: Infinity,
      maxBodyLength: Infinity,
    });

    res.json(response.data);
  } catch (err) {
    console.error('Error in processImageWithPython:', err.response?.data || err.message);
    res.status(500).json({ error: err.response?.data || err.message });
  }
}

exports.listHistory = async (_req, res) => {
  try {
    const files = fs
      .readdirSync(outputsDir)
      .filter(f => !fs.lstatSync(path.join(outputsDir, f)).isDirectory())
      .map(name => ({
        name,
        url: `/outputs/${name}`,
        time: fs.statSync(path.join(outputsDir, name)).mtimeMs
      }))
      .sort((a, b) => b.time - a.time);

    res.json({ ok: true, files });
  } catch (err) {
    console.error(err);
    res.status(500).json({ ok: false, error: "History read failed" });
  }
};
