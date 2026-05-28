const Book = require("../models/BookModel");
const Rating = require("../models/RatingModel");
const User = require("../models/UserModel");

// GET /dashboard/stats
exports.stats = (req, res, next) => {
  Promise.all([
    Book.countDocuments(),
    Rating.countDocuments(),
    User.countDocuments(),
    Book.countDocuments({ cluster_id: { $ne: null } }),
  ])
    .then(([totalBooks, totalRatings, totalUsers, booksWithCluster]) => {
      res.json({
        totalBooks,
        totalRatings,
        totalUsers,
        booksWithCluster,
        algorithmsComplete: booksWithCluster > 0,
      });
    })
    .catch(next);
};

// GET /dashboard/clusters
exports.clusters = (req, res, next) => {
  Book.aggregate([
    { $match: { cluster_id: { $ne: null } } },
    {
      $group: {
        _id: { cluster_id: "$cluster_id", cluster_label: "$cluster_label" },
        count: { $sum: 1 },
        avgYear: { $avg: "$year" },
      },
    },
    { $sort: { "_id.cluster_id": 1 } },
  ])
    .then((clusters) => {
      res.json({
        data: clusters.map((c) => ({
          cluster_id: c._id.cluster_id,
          cluster_label: c._id.cluster_label,
          count: c.count,
          avgYear: Math.round(c.avgYear),
        })),
      });
    })
    .catch(next);
};

// GET /dashboard/user-clusters
exports.userClusters = (req, res, next) => {
  User.aggregate([
    { $match: { cluster_id: { $ne: null } } },
    {
      $group: {
        _id: { cluster_id: "$cluster_id", cluster_label: "$cluster_label" },
        count: { $sum: 1 },
        avgAge: { $avg: "$demographics.age" },
      },
    },
    { $sort: { "_id.cluster_id": 1 } },
  ])
    .then((clusters) => {
      res.json({
        data: clusters.map((c) => ({
          cluster_id: c._id.cluster_id,
          cluster_label: c._id.cluster_label,
          count: c.count,
          avgAge: Math.round(c.avgAge * 10) / 10,
        })),
      });
    })
    .catch(next);
};

// GET /dashboard/top-books
exports.topBooks = (req, res, next) => {
  const { limit = 10 } = req.query;

  Book.aggregate([
    { $match: { cluster_id: { $ne: null } } },
    {
      $addFields: {
        reviewCount: { $size: "$reviews" },
        avgRating: {
          $cond: {
            if: { $gt: [{ $size: "$reviews" }, 0] },
            then: { $avg: "$reviews.rating" },
            else: 0,
          },
        },
      },
    },
    { $sort: { reviewCount: -1 } },
    { $limit: parseInt(limit) },
    {
      $project: {
        isbn: 1,
        title: 1,
        author: 1,
        year: 1,
        reviewCount: 1,
        avgRating: { $round: ["$avgRating", 2] },
        cluster_label: 1,
      },
    },
  ])
    .then((books) => {
      res.json({ data: books });
    })
    .catch(next);
};

// GET /dashboard/rating-distribution
exports.ratingDistribution = (req, res, next) => {
  Rating.aggregate([
    { $match: { rating: { $ne: null } } },
    { $group: { _id: "$rating", count: { $sum: 1 } } },
    { $sort: { "_id": 1 } },
  ])
    .then((dist) => {
      res.json({
        data: dist.map((d) => ({ rating: d._id, count: d.count })),
      });
    })
    .catch(next);
};

// GET /dashboard/year-distribution
exports.yearDistribution = (req, res, next) => {
  Book.aggregate([
    { $match: { year: { $gt: 0, $lt: 10000 } } },
    {
      $bucket: {
        groupBy: "$year",
        boundaries: [1900, 1950, 1960, 1970, 1980, 1990, 1995, 2000, 2005, 2010, 2025],
        default: "Other",
        output: { count: { $sum: 1 } },
      },
    },
  ])
    .then((dist) => {
      res.json({
        data: dist.map((d) => ({
          range: d._id === "Other" ? "Other" : `${d._id}-${d._id + (d._id < 1960 ? 50 : 10)}`,
          count: d.count,
        })),
      });
    })
    .catch(next);
};

// GET /dashboard/top-publishers
exports.topPublishers = (req, res, next) => {
  const { limit = 10 } = req.query;

  Book.aggregate([
    { $match: { publisher: { $nin: ["", null] } } },
    { $group: { _id: "$publisher", count: { $sum: 1 } } },
    { $sort: { count: -1 } },
    { $limit: parseInt(limit) },
  ])
    .then((pubs) => {
      res.json({
        data: pubs.map((p) => ({ publisher: p._id, count: p.count })),
      });
    })
    .catch(next);
};

// GET /dashboard/association-rules
exports.associationRules = (req, res, next) => {
  const { isbn } = req.query;

  if (!isbn) {
    return res.status(400).json({ message: "isbn query parameter required" });
  }

  Book.findOne({ isbn }, { association_rules: 1, title: 1, isbn: 1 })
    .then((book) => {
      if (!book) return res.status(404).json({ message: "Book not found" });

      const rules = book.association_rules || [];
      const relatedIsbns = rules.map((r) => r.related_isbn);

      return Book.find(
        { isbn: { $in: relatedIsbns } },
        { isbn: 1, title: 1, author: 1 }
      ).then((relatedBooks) => {
        const bookMap = {};
        relatedBooks.forEach((b) => {
          bookMap[b.isbn] = { title: b.title, author: b.author };
        });

        res.json({
          book: { isbn: book.isbn, title: book.title },
          rules: rules.map((r) => ({
            ...r.toObject(),
            related_title: bookMap[r.related_isbn]?.title || "Unknown",
            related_author: bookMap[r.related_isbn]?.author || "Unknown",
          })),
        });
      });
    })
    .catch(next);
};
