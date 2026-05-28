const errorHandler = (err, req, res, next) => {
  console.error(err.stack);

  let statusCode = err.statusCode || 500;

  // Handle Mongoose validation errors
  if (err.name === "ValidationError") {
    const messages = Object.values(err.errors).map((val) => val.message);
    return res.status(400).json({
      success: false,
      message: messages.join(", "),
    });
  }

  // Handle Mongoose casting errors
  if (err.name === "CastError") {
    const message = `Invalid ID: ${err.path}`;
    return res.status(400).json({ success: false, message });
  }

  // Handle duplicate key errors
  if (err.code === 11000) {
    const field = Object.keys(err.keyValue)[0];
    const message = `Duplicate value for field: ${field}`;
    return res.status(400).json({ success: false, message });
  }

  // Handle unauthorized errors
  if (err.name === "UnauthorizedError") {
    return res.status(401).json({
      success: false,
      message: "Not authorized to access this resource",
    });
  }

  const errorResponse = {
    success: false,
    statusCode,
    message: err.message || "Server Error",
    ...(process.env.NODE_ENV === "development" && { stack: err.stack }),
  };

  return res.status(statusCode).json(errorResponse);
};

module.exports = errorHandler;
