// db.js
const mysql = require('mysql2/promise');

const pool = mysql.createPool({
  host: 'DATABASE_HOSTNAME',
  port: 'DATABASE_PORT',
  user: 'DATABASE_USERNAME',
  password: 'DATABASE_PASSWORD',
  database: 'DATABASE_NAME',
  waitForConnections: true,
  connectionLimit: 10,
  queueLimit: 0,
});

async function testConnection() {
  try {
    const connection = await pool.getConnection();
    console.log('Connected to MySQL database');
    connection.release();
  } catch (error) {
    console.error('MySQL connection error:', error);
  }
}

testConnection();

module.exports = pool;
