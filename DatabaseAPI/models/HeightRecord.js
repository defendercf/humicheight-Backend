import db from '../db.js';  // your DB client (e.g., mysql2 pool)

class HeightRecord {
  static async create(imageBuffer, userId) {
    const [result] = await db.execute(
      'INSERT INTO height_records (photo, user_id) VALUES (?, ?)',
      [imageBuffer, userId]
    );
    return result.insertId;
  }

  static async updateHeightAndAnnotatedPhoto(id, height_cm, annotatedPhotoBase64) {
    const query = `
      UPDATE height_records
      SET height_cm = ?,
          photo_analyzed = ?
      WHERE id = ?
    `;
    await db.execute(query, [height_cm, annotatedPhotoBase64, id]);
  }

  static async listByUser(userId, limit = 50) {
    limit = Number(limit);
    if (!Number.isInteger(limit) || limit <= 0) limit = 50;

    const query = `
      SELECT id, photo, height_cm, photo_analyzed, created_at 
      FROM height_records 
      WHERE user_id = ? 
      ORDER BY created_at DESC 
      LIMIT ?
    `;

    const [rows] = await db.execute(query, [userId, limit]);
    return rows;
  }

  static async getByIdAndUser(id, userId) {
    const [rows] = await db.execute(
      'SELECT * FROM height_records WHERE id = ? AND user_id = ?',
      [id, userId]
    );
    return rows[0];
  }

  static async updateHeight(id, height_cm, photo_analyzed) {
    await db.execute(
      'UPDATE height_records SET height_cm = ?, photo_analyzed = ? WHERE id = ?',
      [height_cm, photo_analyzed, id]
    );
  }
}

export default HeightRecord;
