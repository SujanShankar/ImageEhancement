const express = require("express");
const cors = require("cors");
const path = require("path");
const fs = require("fs");
require("dotenv").config();

const imageRoutes = require("./routes/imageRoutes");

const app = express();
const PORT = process.env.PORT || 5000;
const ORIGIN = process.env.ORIGIN || "http://localhost:3000";

// ensure storage folders exist
const uploadsDir = path.join(__dirname, "uploads");
const outputsDir = path.join(__dirname, "outputs");
[uploadsDir, outputsDir].forEach((dir) => {
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
});

app.use(
  cors({
    origin: ORIGIN,
    credentials: false
  })
);
app.use(express.json());

// static hosting for downloads
app.use("/outputs", express.static(outputsDir));
app.use("/uploads", express.static(uploadsDir));

// routes
app.use("/api/images", imageRoutes);

// health
app.get("/api/health", (_, res) => res.json({ ok: true }));

app.listen(PORT, () => {
  console.log(`✅ Backend running on http://localhost:${PORT}`);
  console.log(`📂 Outputs served from /outputs`);
});
