const bookService = require("../services/bookService");

// GET /books
exports.getAll = (req, res, next) => {
  const { page = 1, limit = 20, search, cluster_id, cluster_label,
          sort_by = "title", sort_order = "asc" } = req.query;
  const query = {};

  // Text search
  if (search) {
    query.$or = [
      { title: { $regex: search, $options: "i" } },
      { author: { $regex: search, $options: "i" } },
      { isbn: { $regex: search, $options: "i" } },
    ];
  }

  // Algorithm field filters
  if (cluster_id !== undefined) query.cluster_id = parseInt(cluster_id);
  if (cluster_label) query.cluster_label = cluster_label;

  // Sorting
  const sortField = sort_by === "year" ? "year" :
                    sort_by === "cluster_id" ? "cluster_id" : "title";
  const sortDir = sort_order === "desc" ? -1 : 1;

  bookService.findAll(query, parseInt(page), parseInt(limit), { [sortField]: sortDir })
    .then(({ total, books }) => {
      res.json({ total, page: parseInt(page), limit: parseInt(limit), data: books });
    })
    .catch(next);
};

// GET /books/:isbn
exports.getOne = (req, res, next) => {
  bookService.findByIsbn(req.params.isbn)
    .then((book) => {
      if (!book) return res.status(404).json({ message: "Book not found" });
      res.json({ data: book });
    })
    .catch(next);
};

// POST /books
exports.create = (req, res, next) => {
  bookService.create(req.body)
    .then((book) => {
      res.status(201).json({ message: "Book created", data: book });
    })
    .catch(next);
};

// PUT /books/:isbn
exports.update = (req, res, next) => {
  bookService.updateByIsbn(req.params.isbn, req.body)
    .then((book) => {
      if (!book) return res.status(404).json({ message: "Book not found" });
      res.json({ message: "Book updated", data: book });
    })
    .catch(next);
};

// DELETE /books/:isbn
exports.remove = (req, res, next) => {
  bookService.deleteByIsbn(req.params.isbn)
    .then((book) => {
      if (!book) return res.status(404).json({ message: "Book not found" });
      res.json({ message: "Book deleted" });
    })
    .catch(next);
};
