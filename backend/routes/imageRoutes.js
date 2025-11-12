const express = require("express");
const multer = require("multer");
const path = require("path");

const {
  processImageWithPython,
  listHistory
} = require("../controllers/imageController");

const router = express.Router(); // <-- This line defines 'router'
const upload = multer({ dest: 'uploads/' });

// POST /api/images/process
router.post('/process', upload.single('file'), processImageWithPython);
//                        ^^^^^^
// This must match the field name in your frontend FormData: fd.append("file", file);

// GET /api/images/history
router.get("/history", listHistory);

module.exports = router;
