/**
 * Seed script - creates initial admin user.
 * Usage: node seed.js
 */
require("dotenv").config();
const mongoose = require("mongoose");
const DBusers = require("./models/DbUserModel");

const seedAdmin = async () => {
  try {
    await mongoose.connect(process.env.MONGODB_URI, {
      dbName: `${process.env.MONGO_DB}`,
    });
    console.log("Connected to MongoDB");

    const existing = await DBusers.findOne({ username: "admin" });
    if (existing) {
      console.log("Admin user already exists. Skipping.");
      process.exit(0);
    }

    const admin = await DBusers.create({
      username: "admin",
      password: "admin123", // Change this in production!
      role: 2, // 2 = full admin
    });

    console.log(`Admin user created: ${admin.username} (id: ${admin._id})`);
    process.exit(0);
  } catch (error) {
    console.error("Seed failed:", error.message);
    console.error("Seed failed:", error.stack);
    process.exit(1);
  }
};

seedAdmin();
