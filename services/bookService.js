const Book = require("../models/BookModel");

exports.findAll = (query, page, limit, sort = { title: 1 }) => {
  return Book.countDocuments(query).exec()
    .then((total) => {
      return Book.find(query)
        .sort(sort)
        .skip((page - 1) * limit)
        .limit(limit)
        .select("-reviews.processed_tokens")
        .exec()
        .then((books) => ({ total, books }));
    });
};

exports.findByIsbn = (isbn) => {
  return Book.findOne({ isbn }).exec();
};

exports.create = (data) => {
  const book = new Book(data);
  return book.save();
};

exports.updateByIsbn = (isbn, data) => {
  return Book.findOneAndUpdate({ isbn }, data, {
    new: true,
    runValidators: true,
  }).exec();
};

exports.deleteByIsbn = (isbn) => {
  return Book.findOneAndDelete({ isbn }).exec();
};
