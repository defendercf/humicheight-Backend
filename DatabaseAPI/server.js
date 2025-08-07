const express = require('express');
const authRoutes = require('./routes/authRoutes');
const heightRoutes = require('./routes/heightRoutes');

const app = express();
const port = 3000;

app.use(express.json());

app.use('/api/auth', authRoutes);
app.use('/api/height', heightRoutes);

app.listen(port, () => {
  console.log(`Server running at http://localhost:${port}`);
});
