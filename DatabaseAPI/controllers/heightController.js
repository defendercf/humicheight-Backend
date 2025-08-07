import HeightRecord from '../models/HeightRecord.js';

import axios from 'axios';
import FormData from 'form-data';

async function callMLService(base64Image, filename = 'image.png') {
  const imageBuffer = Buffer.from(base64Image, 'base64');

  const formData = new FormData();
  formData.append('file', imageBuffer, filename);

  const response = await axios.post('http://localhost:8020/predict-height/', formData, {
    headers: {
      ...formData.getHeaders(),
    },
  });

  return response.data; // { predicted_height_cm, annotated_image_base64 }
}


export async function uploadPhoto(req, res){
  if (!req.file) return res.status(400).json({ error: 'No photo uploaded' });

  try {
    const userId = req.user.userId;
    const id = await HeightRecord.create(req.file.buffer, userId);
    res.json({ id });
  } catch (err) {
    console.error('Upload error:', err);
    res.status(500).json({ error: 'Failed to upload photo' });
  }
};

export async function submitData(req, res) {
  const { id } = req.body;
  console.log('Received request with id:', id);
  if (!id) return res.status(400).json({ error: 'Missing record id' });

  try {
    const userId = req.user.userId;
    console.log('Authenticated userId:', userId);  // <-- log authenticated userId
    const record = await HeightRecord.getByIdAndUser(id, userId);
    console.log('Fetched record from DB:', record);
    if (!record) return res.status(404).json({ error: 'Record not found or access denied' });

    let base64Photo = record.photo.toString('base64');

    // Call ML service with base64 image string
    const heightResult = await callMLService(base64Photo);

    // Update DB with predicted height and annotated image base64
    await HeightRecord.updateHeightAndAnnotatedPhoto(
      id,
      heightResult.predicted_height_cm,
      heightResult.annotated_image_base64
    );

    res.json({
      message: 'Height and annotated photo updated successfully',
      height_cm: heightResult.predicted_height_cm,
      photo_analyzed: heightResult.annotated_image_base64,
    });
  } catch (err) {
    console.error('Submit data error:', err);
    res.status(500).json({ error: 'Failed to calculate height and update photo' });
  }
};

export async function listRecords(req, res) {
  try {
    const userId = req.user.userId;
    const rows = await HeightRecord.listByUser(userId);
    const records = rows.map(r => ({
      ...r,
      photo_base64: r.photo.toString('base64'),
      photo: undefined,
    }));
    res.json(records);
  } catch (err) {
    console.error('List records error:', err);
    res.status(500).json({ error: 'Failed to fetch records' });
  }
};

export async function getRecordById(req, res) {
  const id = req.params.id;
  try {
    const userId = req.user.userId;
    const record = await HeightRecord.getByIdAndUser(id, userId);
    if (!record) return res.status(404).json({ error: 'Record not found or access denied' });

    res.json({
      ...record,
      photo_base64: record.photo.toString('base64'),
      photo: undefined,
    });
  } catch (err) {
    console.error('Get record error:', err);
    res.status(500).json({ error: 'Failed to fetch record' });
  }
};
