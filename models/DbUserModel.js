const mongoose = require("mongoose");
const bcrypt = require("bcryptjs");

// ============================================================================
// DATABASE-USER COLLECTION SCHEMA
// ============================================================================

const dbusers = new mongoose.Schema(
  {
    username: { type: String, required: true, unique: true, trim: true },
    avatar: { type: String, default: "https://placehold.co/64x64" },
    password: { type: String, required: true },
    role: { type: Number, default: 0, min: 0, max: 2 }, // 0=visitor, 1=admin(CRUD), 2=admin(full)
    createdAt: {
      type: Date,
      default: Date.now,
    },
    updatedAt: {
      type: Date,
      default: Date.now,
      index: true,
    },
  },
  { collection: "dbusers", versionKey: false, timestamps: true },
);

// Hash password before saving
dbusers.pre("save", async function () {
  if (!this.isModified("password")) return;
  const salt = await bcrypt.genSalt(10);
  this.password = await bcrypt.hash(this.password, salt);
});

// Compare password method
dbusers.methods.comparePassword = async function (candidatePassword) {
  return bcrypt.compare(candidatePassword, this.password);
};

module.exports = mongoose.model("DBusers", dbusers);
