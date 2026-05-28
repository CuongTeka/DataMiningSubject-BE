const mongoose = require("mongoose");

// ============================================================================
// BOOKS RATINGS COLLECTION SCHEMA
// ============================================================================

const ratingsSchema = new mongoose.Schema(
  {
    user_id: {
      type: String,
      required: true,
    },
    isbn: {
      type: String,
      required: true,
    },
    rating: {
      type: Number,
      min: 0,
      max: 5,
    },

    createdAt: {
      type: Date,
      default: Date.now,
    },
  },
  { collection: "ratings" },
);

// Index for fast lookups by ISBN (common query pattern)
ratingsSchema.index({ isbn: 1, rating: -1 });

module.exports = mongoose.model("Rating", ratingsSchema);
