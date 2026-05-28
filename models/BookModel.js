const mongoose = require("mongoose");

// ============================================================================
// BOOKS COLLECTION SCHEMA
// ============================================================================

const booksSchema = new mongoose.Schema(
  {
    isbn: {
      type: String,
      required: true,
      unique: true,
      sparse: false,
      trim: true,
    },

    title: {
      type: String,
      required: true,
      maxlength: 500,
      trim: true,
    },

    author: {
      type: String,
      required: true,
      trim: true,
    },

    author_normalized: {
      type: String,
      index: "text",
    },

    year: {
      type: Number,
      min: 0,
      max: 10000,
    },

    publisher: {
      type: String,
      trim: true,
    },

    image_urls: {
      type: {
        small: String,
        medium: String,
        large: String,
      },
      default: null,
    },

    reviews: [
      {
        id: { type: String, required: true, trim: true },
        raw_text: {
          type: String,
          default: "",
        },
        cleaned_text: {
          type: String,
          default: "",
        },
        text_length: {
          type: Number,
          min: 0,
          default: 0,
        },
        has_content: {
          type: Boolean,
          default: false,
        },
        rating: {
          type: Number,
          min: 0,
          max: 5,
        },
        processed_tokens: [
          {
            type: String,
            trim: true,
          },
        ],
        metadata: {
          length: { type: Number },
          has_html_tags: { type: Boolean, default: false },
          parsed_at: {
            type: Date,
            default: Date.now,
          },
        },
      },
    ],

    // ---- K-Means Clustering ----
    cluster_id: {
      type: Number,
      default: null,
    },
    cluster_label: {
      type: String,
      default: null,
    },

    // ---- Apriori/FP-Growth Association Rules ----
    association_rules: [
      {
        related_isbn: { type: String, trim: true },
        confidence: { type: Number, min: 0, max: 1 },
        support: { type: Number, min: 0, max: 1 },
        lift: { type: Number, min: 0 },
      },
    ],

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
  {
    collection: "books",
    timestamps: true,
  }
);

module.exports = mongoose.model("Book", booksSchema);
