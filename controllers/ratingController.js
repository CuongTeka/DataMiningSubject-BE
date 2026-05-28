const ratingService = require("../services/ratingService");

// GET /ratings
exports.getAll = (req, res, next) => {
  const { page = 1, limit = 50, isbn, user_id } = req.query;
  const query = {};
  if (isbn) query.isbn = isbn;
  if (user_id) query.user_id = user_id;

  ratingService.findAll(query, parseInt(page), parseInt(limit))
    .then(({ total, ratings }) => {
      res.json({ total, page: parseInt(page), limit: parseInt(limit), data: ratings });
    })
    .catch(next);
};

// POST /ratings
exports.create = (req, res, next) => {
  ratingService.create(req.body)
    .then((rating) => {
      res.status(201).json({ message: "Rating created", data: rating });
    })
    .catch(next);
};

// PUT /ratings/:id
exports.update = (req, res, next) => {
  ratingService.updateById(req.params.id, req.body)
    .then((rating) => {
      if (!rating) return res.status(404).json({ message: "Rating not found" });
      res.json({ message: "Rating updated", data: rating });
    })
    .catch(next);
};

// DELETE /ratings/:id
exports.remove = (req, res, next) => {
  ratingService.deleteById(req.params.id)
    .then((rating) => {
      if (!rating) return res.status(404).json({ message: "Rating not found" });
      res.json({ message: "Rating deleted" });
    })
    .catch(next);
};
