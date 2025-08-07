const mysql = require('mysql2/promise');
const bcrypt = require('bcrypt');
const pool = require('../db');

class User {
  static async findByemail(email) {
    const [rows] = await pool.execute('SELECT * FROM users WHERE email = ?', [email]);
    return rows[0];
  }

  static async create(email, password) {
    const password_hash = await bcrypt.hash(password, 10);
    const [result] = await pool.execute('INSERT INTO users (email, password_hash) VALUES (?, ?)', [email, password_hash]);
    return { id: result.insertId, email };
  }

  static async verifyPassword(user, password) {
    return await bcrypt.compare(password, user.password_hash);
  }
  static async findById(id) {
    const [rows] = await pool.execute('SELECT * FROM users WHERE id = ?', [id]);
    return rows[0];
  }
}

module.exports = User;
