const express = require('express');
const multer = require('multer');
const router = express.Router();
const heightController = require('../controllers/heightController');
const authenticateToken = require('../middleware/auth');

const upload = multer({ storage: multer.memoryStorage() });

router.post('/upload-photo', authenticateToken, upload.single('photo'), heightController.uploadPhoto);
router.post('/submit-data', authenticateToken, heightController.submitData);
router.get('/records', authenticateToken, heightController.listRecords);
router.get('/record/:id', authenticateToken, heightController.getRecordById);

module.exports = router;
