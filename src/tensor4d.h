#pragma once
#include <initializer_list>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <functional>
#include <iostream>
#include <iomanip>
#include "matrix.h"



class Tensor4D
{
public:
	class Storage
	{
	public:
		Storage(size_t Size) : m_Size(Size), m_Data(new float[Size])
		{
			std::fill(m_Data, m_Data + m_Size, 0.0f);
		}

		Storage(size_t Size, const float* Data) : m_Size(Size), m_Data(new float[Size])
		{
			std::copy(Data, Data + Size, m_Data);
		}

		Storage(const std::vector<float>& Data) : m_Size(Data.size()), m_Data(new float[Data.size()])
		{
			std::copy(Data.begin(), Data.end(), m_Data);
		}

		~Storage()
		{
			delete[] m_Data;
			m_Data = nullptr;
			m_Size = 0;
		}

		float* SetData() { return m_Data; }
		const float* GetData() const { return m_Data; }

		size_t GetSize() const { return m_Size; }

	private:
		size_t m_Size;
		float* m_Data;
	};



	struct Shape
	{
		Shape() = default;

		Shape(std::vector<size_t> Shape)
		{
			for (size_t i = 0; i < 4 - Shape.size(); i++)
				size[i] = 1;
			for (size_t i = 0; i < Shape.size(); i++)
				size[i + (4 - Shape.size())] = Shape[i];

			ComputeStrides();
		}

		Shape(std::vector<size_t> Shape, std::vector<size_t> Strides)
		{
			for (size_t i = 0; i < 4 - Shape.size(); i++)
				size[i] = 1;
			for (size_t i = 0; i < Shape.size(); i++)
				size[i + (4 - Shape.size())] = Shape[i];

			for (size_t i = 0; i < 4; i++)
				stride[i] = Strides[i];
		}

		Shape& operator=(const Shape& S)
		{
			for (size_t i = 0; i < 4; i++)
			{
				size[i]   = S.size[i];
				stride[i] = S.stride[i];
			}
			return *this;
		}

		bool operator==(const Shape& S) const
		{
			for (size_t i = 0; i < 4; i++)
			{
				if (size[i] != S.size[i])
					return false;
			}
			return true;
		}

		bool operator!=(const Shape& S) const
		{
			for (size_t i = 0; i < 4; i++)
			{
				if (size[i] != S.size[i])
					return true;
			}
			return false;
		}

		void Save(std::ostream& os) const
		{
			// write shape
			for (size_t i = 0; i < 4; i++)
				os.write(reinterpret_cast<const char*>(&size[i]), sizeof(size_t));

			for (size_t i = 0; i < 4; i++)
				os.write(reinterpret_cast<const char*>(&stride[i]), sizeof(size_t));
		}

		Shape(std::istream& is)
		{
			// read shape
			for (size_t i = 0; i < 4; i++)
				is.read(reinterpret_cast<char*>(&size[i]), sizeof(size_t));

			for (size_t i = 0; i < 4; i++)
				is.read(reinterpret_cast<char*>(&stride[i]), sizeof(size_t));
		}

		size_t ComputeSize() const
		{
			size_t s = 1;
			for (size_t i = 0; i < 4; i++)
				s *= size[i];
			return s;
		}

		void ComputeStrides()
		{
			size_t cur_stride = 1;
			for (int i = 3; i >= 0; i--)
			{
				stride[i] = cur_stride;
				cur_stride *= size[i];
			}
		}

		size_t Dim() const
		{
			size_t dim = 0;
			for (size_t i = 0; i < 4; i++)
			{
				if (size[i] > 1)
					dim++;
			}
			return dim;
		}

		size_t Index(size_t b, size_t d, size_t i, size_t j) const
		{
			return b * stride[0] + d * stride[1] + i * stride[2] + j * stride[3];
		}

		size_t& operator[](size_t idx)
		{
			if (idx >= 4)
				throw std::out_of_range("Shape index out of bounds");

			return size[idx];
		}

		const size_t& operator[](size_t idx) const
		{
			if (idx >= 4)
				throw std::out_of_range("Shape index out of bounds");

			return size[idx];
		}

		bool IsContiguous() const
		{
			size_t expected_stride = 1;

			for (int i = 3; i >= 0; --i)
			{
				if (stride[i] != expected_stride)
					return false;

				expected_stride *= size[i];
			}

			return true;
		}

		size_t size[4];
		size_t stride[4];
	};



	Tensor4D() {}

	Tensor4D(const Tensor4D& T) : m_Storage(T.m_Storage), m_Shape(T.m_Shape), m_Offset(T.m_Offset)
	{}

	~Tensor4D()
	{}

	Tensor4D& operator=(const Tensor4D& T)
	{
		m_Storage = T.m_Storage;
		m_Shape   = T.m_Shape;
		m_Offset  = T.m_Offset;
		return *this;
	}

	void CopyFrom(const Tensor4D& src)
	{
		if (GetSize() != src.GetSize())
			throw std::runtime_error("Size does not match data size");

		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");
		if (!src.IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		// assumes contiguous storage
		std::copy(src.Data(), src.Data() + GetSize(), Data());
	}

	void Save(std::ostream& os) const
	{
		// write data
		if (!m_Shape.IsContiguous())
			throw std::runtime_error("Save only supports contiguous tensors");

		os.write(reinterpret_cast<const char*>(m_Storage->GetData() + m_Offset), m_Shape.ComputeSize() * sizeof(float));
	}

	Tensor4D(Shape Shape, std::istream& is) : m_Shape(Shape)
	{
		size_t n = Shape.ComputeSize();

		// allocate new storage
		std::vector<float> buffer(n);
		is.read(reinterpret_cast<char*>(buffer.data()), n * sizeof(float));

		// replace storage
		m_Storage = std::make_shared<Storage>(m_Shape.ComputeSize(), buffer.data());
	}

	Tensor4D(Tensor4D&&) noexcept = default;
	Tensor4D& operator=(Tensor4D&&) noexcept = default;

	Tensor4D(std::vector<size_t> Shape) : m_Shape(Shape)
	{
		m_Storage = std::make_shared<Storage>(m_Shape.ComputeSize());
	}

	Tensor4D(const Shape& Shape) : m_Shape(Shape)
	{
		m_Storage = std::make_shared<Storage>(m_Shape.ComputeSize());
	}

	Tensor4D(const std::vector<size_t>& Shape, const std::vector<float>& Data): m_Storage(std::make_shared<Storage>(Data)), m_Shape(Shape)
	{
		if (m_Shape.ComputeSize() != Data.size())
			throw std::runtime_error("Shape does not match data size");
	}

	Tensor4D(const std::vector<size_t>& Shape, const float* Data) : m_Shape(Shape)
	{
		m_Storage = std::make_shared<Storage>(m_Shape.ComputeSize(), Data);
	}

	Tensor4D Clone() const
	{
		Tensor4D out(m_Shape);

		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		// assumes contiguous storage
		std::copy(Data(), Data() + GetSize(), out.Data());
		return out;
	}

	bool IsContiguous() const { return m_Shape.IsContiguous(); }

	Tensor4D Reshape(const std::vector<size_t>& newShape) const
	{
		size_t newSize = 1;

		for (auto s : newShape)
			newSize *= s;

		if (GetSize() != newSize)
			throw std::runtime_error("Reshape: size mismatch");

		return Tensor4D(m_Storage, Shape(newShape), m_Offset); // shallow copy (same data!)
	}

	float operator[](size_t Index) const
	{
		if (Index >= GetSize())
			throw std::out_of_range("Index out of bounds");

		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		return m_Storage->GetData()[m_Offset + Index];
	}

	float& operator[](size_t Index)
	{
		if (Index >= GetSize())
			throw std::out_of_range("Index out of bounds");

		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		return m_Storage->SetData()[m_Offset + Index];
	}

	Tensor4D Reshape(const Shape& newShape) const
	{
		if (newShape.ComputeSize() != m_Shape.ComputeSize())
			throw std::runtime_error("reshape size mismatch");

		Tensor4D out;

		out.m_Storage = m_Storage;
		out.m_Shape = newShape;

		return out;
	}

	/*Tensor4D View(const std::vector<size_t>& new_shape) const
	{
		return Tensor4D(m_Storage, new_shape);
	}*/

	Tensor4D ViewBatch(size_t batch) const
	{
		if (batch >= GetBatches())
			throw std::out_of_range("Batch index out of range");

		// neue Shape: 1 x cols (eine Zeile)
		Shape new_shape = Shape({ 1, GetDepth(), GetRows(), GetColumns()}, // New shape
			{ m_Shape.stride[0], m_Shape.stride[1], m_Shape.stride[2], m_Shape.stride[3] }); // New strides

		// Offset springt auf die gewünschte Zeile
		size_t new_offset = m_Offset + batch * m_Shape.stride[0];

		return Tensor4D(m_Storage, new_shape, new_offset);
	}

	Tensor4D ViewRow(size_t batch, size_t depth, size_t row) const
	{
		if (row >= GetRows())
			throw std::out_of_range("Row index out of range");

		// neue Shape: 1 x cols (eine Zeile)
		Shape new_shape = Shape({1, 1, 1, GetColumns()}, // New shape
								{ 0, 0, 0, m_Shape.stride[3] }); // New strides

		// Offset springt auf die gewünschte Zeile
		size_t new_offset = m_Offset + batch * m_Shape.stride[0] + depth * m_Shape.stride[1] + row * m_Shape.stride[2];

		return Tensor4D(m_Storage, new_shape, new_offset);
	}

	Tensor4D ViewColumn(size_t batch, size_t depth, size_t col) const
	{
		Shape new_shape = Shape({ 1, 1, GetRows(), 1}, // New shape
			{ 0, 0, m_Shape.stride[2], 0 }); // New strides

		size_t new_offset = m_Offset + batch * m_Shape.stride[0] + depth * m_Shape.stride[1] + col * m_Shape.stride[3];

		return Tensor4D(m_Storage, new_shape, new_offset);
	}

	Tensor4D ViewColumn(size_t Column) const
	{
		return ViewColumn(0, 0, Column);
	}

	size_t Dim() const { return m_Shape.Dim(); }
	const size_t* Strides() const { return m_Shape.stride; }
	size_t Offset() const { return m_Offset; }

	size_t GetSize() const
	{
		return m_Shape.ComputeSize();
	}

	void SetZero()
	{
		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");
		std::fill(Data(), Data() + GetSize(), 0.0f);
	}

	void SetOne()
	{
		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");
		std::fill(Data(), Data() + GetSize(), 1.0f);
	}

	void SetIdentity()
	{
		SetZero();

		for (size_t b = 0; b < GetBatches(); b++)
			for (size_t d = 0; d < GetDepth(); d++)
			{
				size_t minDim = std::min(GetRows(), GetColumns());

				for (size_t i = 0; i < minDim; ++i)
					At(b, d, i, i) = 1.0f;
			}
	}

	float* Data()
	{
		return m_Storage->SetData() + m_Offset;
	}

	const float* Data() const
	{
		return m_Storage->GetData() + m_Offset;
	}

	/*inline size_t Index(const std::vector<size_t>& idx) const
	{
		size_t offset = m_Offset;

		for (size_t i = 0; i < 4; i++)
			offset += idx[i] * m_Strides[i];

		return offset;
	}

	std::vector<size_t> BroadcastStrides(const std::vector<size_t>& outShape) const
	{
		std::vector<size_t> result(outShape.size(), 0);

		size_t ndimDiff = outShape.size() - Dim();

		for (size_t i = 0; i < Dim(); i++)
		{
			if (m_Shape[i] == 1)
				result[i + ndimDiff] = 0;
			else
				result[i + ndimDiff] = m_Strides[i];
		}

		return result;
	}*/

	float At(size_t r, size_t c) const
	{
		return At(0, 0, r, c);
	}

	float& At(size_t r, size_t c)
	{
		return At(0, 0, r, c);
	}

	float At(size_t b, size_t d, size_t r, size_t c) const
	{
		if (b >= m_Shape[0] || d >= m_Shape[1] || r >= m_Shape[2] || c >= m_Shape[3])
			throw std::out_of_range("Tensor4D::At(b,d,r,c) index out of bounds");

		size_t idx = m_Shape.Index(b, d, r, c);
		return m_Storage->GetData()[m_Offset + idx];
	}

	float& At(size_t b, size_t d, size_t r, size_t c)
	{
		if (b >= m_Shape[0] || d >= m_Shape[1] || r >= m_Shape[2] || c >= m_Shape[3])
			throw std::out_of_range("Tensor4D::At(b,d,r,c) index out of bounds");

		size_t idx = m_Shape.Index(b, d, r, c);
		return m_Storage->SetData()[m_Offset + idx];
	}

	float At(const std::vector<size_t>& idx) const
	{
		if (idx[0] >= m_Shape[0] || idx[1] >= m_Shape[1] || idx[2] >= m_Shape[2] || idx[3] >= m_Shape[3])
			throw std::out_of_range("Tensor4D::At(b,d,r,c) index out of bounds");

		size_t index = m_Shape.Index(idx[0], idx[1], idx[2], idx[3]);
		return m_Storage->GetData()[m_Offset + index];
	}

	float& At(const std::vector<size_t>& idx)
	{
		if (idx[0] >= m_Shape[0] || idx[1] >= m_Shape[1] || idx[2] >= m_Shape[2] || idx[3] >= m_Shape[3])
			throw std::out_of_range("Tensor4D::At(b,d,r,c) index out of bounds");

		size_t index = m_Shape.Index(idx[0], idx[1], idx[2], idx[3]);
		return m_Storage->SetData()[m_Offset + index];
	}

	Tensor4D Transpose()
	{
		Shape newShape = m_Shape;

		std::swap(newShape.size[2],   newShape.size[3]);   // rows <-> cols
		std::swap(newShape.stride[2], newShape.stride[3]); // strides anpassen

		return Tensor4D(m_Storage, newShape, m_Offset);
	}

	const Shape& GetShape() const { return m_Shape; }

	size_t GetBatches() const { return m_Shape[0]; }
	size_t GetDepth() const { return m_Shape[1]; }
	size_t GetRows() const { return m_Shape[2]; }
	size_t GetColumns() const { return m_Shape[3]; }

	std::string Shape2String() const
	{
		return std::to_string(m_Shape[0]) + "x" + std::to_string(m_Shape[1]) + "x" + std::to_string(m_Shape[2]) + "x" + std::to_string(m_Shape[3]);
	}

	void Print() const
	{
		std::cout << "Tensor (" << Shape2String() << ")\n";
		std::cout << "Offset: " << m_Offset << "\n";
		std::cout << "Strides: ";

		for (size_t i = 0; i < 4; i++)
		{
			std::cout << m_Shape.stride[i];
			if (i + 1 < 4) std::cout << ", ";
		}
		std::cout << "\nValues:\n";

		// ND fallback (flattened view)
		std::cout << "[flattened]\n[ ";
		for (size_t i = 0; i < GetSize(); i++)
		{
			std::cout << std::fixed << std::setprecision(2) << Data()[i] << " ";
		}
		std::cout << "]\n\n";
	}

	void PrintStats() const
	{
		std::cout << "Tensor (" << Shape2String() << ")\n";

		float mean = Mean();
		float var  = Var();
		float max  = Max();
		float min  = Min();

		printf("Mean: %.2f, Var: %.2f, Max: %.2f, Min: %.2f\n\n", mean, var, max, min);
	}

	void PrintAsImage() const
	{
		for (size_t r = 0; r < GetRows(); r++)
		{
			for (size_t c = 0; c < GetColumns(); c++)
			{
				if (At(0, 0, r, c) > 0.5f)
					printf("#");
				else
					printf(" ");
			}

			printf("\n");
		}

		printf("\n");
	}

	void SetRow(size_t batch, size_t depth, size_t row, const std::vector<float>& vec)
	{
		size_t cols = GetColumns();

		if (vec.size() != cols)
			throw std::runtime_error("Row size mismatch");

		for (size_t c = 0; c < cols; c++)
			At(batch, depth, row, c) = vec[c];
	}

	void SetRow(size_t batch, size_t depth, size_t row, const float* pvec)
	{
		size_t cols = GetColumns();

		for (size_t c = 0; c < cols; c++)
			At(batch, depth, row, c) = pvec[c];
	}

	void SetColumn(size_t batch, size_t depth, size_t col, const std::vector<float>& vec)
	{
		size_t rows = GetRows();

		if (vec.size() != rows)
			throw std::runtime_error("Column size mismatch");

		for (size_t r = 0; r < rows; r++)
			At(batch, depth, r, col) = vec[r];
	}

	void SetColumn(size_t batch, size_t depth, size_t col, const float* pvec)
	{
		size_t rows = GetRows();

		for (size_t r = 0; r < rows; r++)
			At(batch, depth, r, col) = pvec[r];
	}


	Tensor4D Sum() const
	{
		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		float sum = 0.0f;
		for (size_t i = 0; i < GetSize(); i++)
			sum += Data()[i];
		return Tensor4D({ 1, 1, 1, 1 }, { sum });
	}

	float Mean() const
	{
		return Sum().At(0, 0, 0, 0) / (float)GetSize();
	}

	float Var() const
	{
		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		float mean = Mean();
		float sum = 0.0;
		for (size_t i = 0; i < GetSize(); i++)
			sum += (Data()[i] - mean) * (Data()[i] - mean);
		return sum / (float)GetSize();
	}

	float Std() const
	{
		return sqrtf(Var());
	}

	float Min() const
	{
		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		float min = Data()[0];
		for (size_t i = 1; i < GetSize(); i++)
		{
			if (Data()[i] < min)
				min = Data()[i];
		}
		return min;
	}

	float Max() const
	{
		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		float max = Data()[0];
		for (size_t i = 1; i < GetSize(); i++)
		{
			if (Data()[i] > max)
				max = Data()[i];
		}
		return max;
	}

	size_t ArgMax(size_t Batch, size_t Depth) const
	{
		if (GetColumns() != 1)
			throw std::runtime_error("ArgMax: invalid columns");

		size_t best_index = 0;
		float best_value = -std::numeric_limits<float>::infinity();

		for (size_t r = 0; r < GetRows(); r++)
		{
			float v = At(Batch, Depth, r, 0);

			if (v > best_value)
			{
				best_value = v;
				best_index = r;
			}
		}

		return best_index;
	}

	Tensor4D Sqrt() const
	{
		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		Tensor4D out(GetShape());
		for (size_t i = 0; i < GetSize(); i++)
			out.Data()[i] = std::sqrtf(Data()[i]);
		return out;
	}

	Tensor4D Sigmoid() const
	{
		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		Tensor4D out(GetShape());
		for (size_t i = 0; i < GetSize(); i++)
		{
			float v = Data()[i];
			float z;

			if (v >= 0.0f)
			{
				z = std::exp(-v);
				z = 1.0f / (1.0f + z);
			}
			else
			{
				z = std::exp(v);
				z = z / (1.0f + z);
			}

			out.Data()[i] = z;
		}

		return out;
	}

	Tensor4D Tanh() const
	{
		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		Tensor4D out(GetShape());
		for (size_t i = 0; i < GetSize(); i++)
			out.Data()[i] = std::tanh(Data()[i]);
		return out;
	}

	Tensor4D ReLU() const
	{
		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		Tensor4D out(GetShape());
		for (size_t i = 0; i < GetSize(); i++)
			out.Data()[i] = std::fmax(0.0f, Data()[i]);
		return out;
	}

	//Derivate of ReLU
	Tensor4D Heaviside() const
	{
		if (!IsContiguous())
			throw std::out_of_range("Not supported for non-contiguous tensors");

		Tensor4D out(GetShape());
		for (size_t i = 0; i < GetSize(); i++)
			out.Data()[i] = (Data()[i] > 0.0f ? 1.0f : 0.0f);
		return out;
	}

	Tensor4D MeanSquaredError(const Tensor4D& Target) const
	{
		if (GetBatches() != Target.GetBatches())
			throw std::runtime_error("Tensor4D MSE: batch size mismatch");

		if (GetDepth() != Target.GetDepth())
			throw std::runtime_error("Tensor4D MSE: depth mismatch");

		if (GetRows() != Target.GetRows())
			throw std::runtime_error("Tensor4D MSE: row mismatch");

		if (GetColumns() != Target.GetColumns())
			throw std::runtime_error("Tensor4D MSE: column mismatch");

		float loss = 0.0f;
		size_t count = 0;

		for (size_t b = 0; b < GetBatches(); b++)
		{
			for (size_t d = 0; d < GetDepth(); d++)
			{
				for (size_t r = 0; r < GetRows(); r++)
				{
					for (size_t c = 0; c < GetColumns(); c++)
					{
						float diff = At(b, d, r, c) - Target.At(b, d, r, c);

						loss += diff * diff;
						count++;
					}
				}
			}
		}

		loss /= (float)(count);

		return Tensor4D({ 1 }, { loss });
	}

	Tensor4D MeanSquaredErrorBackward(const Tensor4D& Target) const
	{
		if (GetShape() != Target.GetShape())
			throw std::runtime_error("MSE Backward: shape mismatch");

		Tensor4D grad(GetShape());

		float N = (float)(GetBatches() * GetDepth() * GetRows() * GetColumns());

		for (size_t b = 0; b < GetBatches(); b++)
		{
			for (size_t d = 0; d < GetDepth(); d++)
			{
				for (size_t r = 0; r < GetRows(); r++)
				{
					for (size_t c = 0; c < GetColumns(); c++)
					{
						float diff = At(b, d, r, c) - Target.At(b, d, r, c);
						grad.At(b, d, r, c) = (2.0f * diff) / N;
					}
				}
			}
		}

		return grad;
	}

	Tensor4D Softmax() const
	{
		Tensor4D out(GetShape());

		for (size_t b = 0; b < GetBatches(); b++)
			for (size_t d = 0; d < GetDepth(); d++)
				for (size_t c = 0; c < GetColumns(); c++)
				{
					float max_value = -std::numeric_limits<float>::infinity();

					// 1. max (stabil)
					for (size_t r = 0; r < GetRows(); r++)
						max_value = std::max(max_value, At(b, d, r, c));

					// 2. exp + sum
					float sum = 0.0f;
					for (size_t r = 0; r < GetRows(); r++)
					{
						float e = std::exp(At(b, d, r, c) - max_value);
						out.At(b, d, r, c) = e;
						sum += e;
					}

					// 3. normalize
					for (size_t r = 0; r < GetRows(); r++)
						out.At(b, d, r, c) /= sum;
				}

		return out;
	}

	Tensor4D CrossEntropy(const Tensor4D& Target) const
	{
		const float epsilon = 0.0001f;
		float loss = 0.0f;

		if (GetBatches() != Target.GetBatches())
			throw std::runtime_error("Tensor4D CrossEntropy size mismatch");
		if (GetDepth() != 1)
			throw std::runtime_error("Tensor4D CrossEntropy depth must be 1");

		// Target only contains the label (Sparse)
		if (Target.GetRows() == 1)
		{
			for (size_t b = 0; b < GetBatches(); b++)
			{
				int label = (int)Target.At(b, 0, 0, 0);

				if (label < 0 || label >= (int)GetRows())
					throw std::runtime_error("Tensor4D CrossEntropy invalid label index");

				float p = At(b, 0, (size_t)label, 0);
				loss -= std::log(p + epsilon);
			}

			return Tensor4D({ 1 }, { loss / GetBatches() });
		}

		// Target is onn-hot vector (Dense)
		if (GetRows() != Target.GetRows())
			throw std::runtime_error("Tensor4D CrossEntropy size mismatch");

		for (size_t b = 0; b < GetBatches(); b++)
				for (size_t r = 0; r < GetRows(); r++)
					loss -= Target.At(b, 0, r, 0) * std::log(At(b, 0, r, 0) + epsilon);

		return Tensor4D({ 1 }, { loss / GetBatches() });
	}

	Tensor4D Softmax_CrossEntropy(const Tensor4D& Target) const
	{
		if (GetBatches() != Target.GetBatches())
			throw std::runtime_error("Tensor4D Softmax_CrossEntropy(): size mismatch");
		if (GetDepth() != 1)
			throw std::runtime_error("Tensor4D Softmax_CrossEntropy depth must be 1");

		// Target only contains the label (Sparse)
		if (Target.GetRows() == 1)
		{
			float loss = 0.0f;

			for (size_t b = 0; b < GetBatches(); b++)
			{
				float max_val = -std::numeric_limits<float>::infinity();

				for (size_t r = 0; r < GetRows(); r++)
					max_val = std::max(max_val, At(b, 0, r, 0));

				float sum = 0.0f;

				for (size_t r = 0; r < GetRows(); r++)
					sum += std::exp(At(b, 0, r, 0) - max_val);

				float log_sum_exp = max_val + std::log(sum);

				int label = (int)Target.At(b, 0, 0, 0);

				if (label < 0 || label >= (int)GetRows())
					throw std::runtime_error("Tensor4D Softmax_CrossEntropy invalid label index");

				loss += log_sum_exp - At(b, 0, label, 0);
			}

			return Tensor4D({ 1 }, { loss / GetBatches() });
		}

		// One-hot encoding
		if (GetRows() != Target.GetRows())
			throw std::runtime_error("Tensor4D Softmax_CrossEntropy(): class count mismatch");

		float loss = 0.0f;

		for (size_t b = 0; b < GetBatches(); ++b)
		{
			float max_val = -std::numeric_limits<float>::infinity();

			for (size_t r = 0; r < GetRows(); r++)
				max_val = std::max(max_val, At(b, 0, r, 0));

			float sum_exp = 0.0f;

			for (size_t r = 0; r < GetRows(); r++)
				sum_exp += std::exp(At(b, 0, r, 0) - max_val);

			float log_sum_exp = max_val + std::log(sum_exp);

			float target_dot_logits = 0.0f;

			for (size_t r = 0; r < GetRows(); r++)
				target_dot_logits += Target.At(b, 0, r, 0) * At(b, 0, r, 0);

			loss += log_sum_exp - target_dot_logits;
		}

		return Tensor4D({ 1 }, { loss / GetBatches() });
	}

	Tensor4D BinaryCrossEntropy(const Tensor4D& Target) const
	{
		if (GetBatches() != Target.GetBatches())
			throw std::runtime_error("Tensor4D BinaryCrossEntropy size mismatch");
		if (GetDepth() != 1)
			throw std::runtime_error("Tensor4D BinaryCrossEntropy depth must be 1");

		const float eps = 0.0001f;
		float loss = 0.0f;
		float N = (float)(GetBatches() * GetRows() * GetColumns());

		for (size_t b = 0; b < GetBatches(); b++)
			for (size_t r = 0; r < GetRows(); r++)
				for (size_t c = 0; c < GetColumns(); c++)
				{
					float p = At(b, 0, r, c);
					float t = Target.At(b, 0, r, c);

					p = std::clamp(p, eps, 1.0f - eps);

					loss += -(t * std::log(p) + (1.0f - t) * std::log(1.0f - p));
				}

		return Tensor4D({ 1 }, { loss / N });
	}

	Tensor4D BinaryCrossEntropy_Backward(const Tensor4D& Target) const
	{
		if (GetShape() != Target.GetShape())
			throw std::runtime_error("Tensor4D BinaryCrossEntropy_Backward: shape mismatch");
		if (GetDepth() != 1)
			throw std::runtime_error("Tensor4D BinaryCrossEntropy_Backward depth must be 1");

		Tensor4D grad(GetShape());

		const float eps = 0.0001f;
		float N = (float)(GetBatches() * GetRows() * GetColumns());

		for (size_t b = 0; b < GetBatches(); b++)
			for (size_t r = 0; r < GetRows(); r++)
				for (size_t c = 0; c < GetColumns(); c++)
				{
					float p = At(b, 0, r, c);
					float t = Target.At(b, 0, r, c);

					float denom = std::max(p * (1.0f - p), eps * (1.0f - eps));
					grad.At(b, 0, r, c) = (p - t) / (denom * N);
				}
		return grad;
	}

	Tensor4D Sigmoid_BinaryCrossEntropy(const Tensor4D& Target) const
	{
		if (GetBatches() != Target.GetBatches())
			throw std::runtime_error("Tensor4D Sigmoid_BinaryCrossEntropy size mismatch");
		if (GetDepth() != 1)
			throw std::runtime_error("Tensor4D Sigmoid_BinaryCrossEntropy depth must be 1");

		const float eps = 0.0001f;
		float loss = 0.0f;
		float N = (float)(GetBatches() * GetRows() * GetColumns());

		for (size_t b = 0; b < GetBatches(); b++)
			for (size_t r = 0; r < GetRows(); r++)
				for (size_t c = 0; c < GetColumns(); c++)
				{
					float v = At(b, 0, r, c);
					float z;

					if (v >= 0.0f)
					{
						z = std::exp(-v);
						z = 1.0f / (1.0f + z);
					}
					else
					{
						z = std::exp(v);
						z = z / (1.0f + z);
					}

					float t = Target.At(b, 0, r, c);

					z = std::clamp(z, eps, 1.0f - eps);

					loss += -(t * std::log(z) + (1.0f - t) * std::log(1.0f - z));
				}

		return Tensor4D({ 1 }, { loss / N });
	}

	Tensor4D Sigmoid_BinaryCrossEntropy_Backward(const Tensor4D& Target) const
	{
		if (GetShape() != Target.GetShape())
			throw std::runtime_error("Tensor4D Sigmoid_BinaryCrossEntropy_Backward: shape mismatch");
		if (GetDepth() != 1)
			throw std::runtime_error("Tensor4D Sigmoid_BinaryCrossEntropy depth must be 1");

		Tensor4D grad(GetShape());

		float N = (float)(GetBatches() * GetRows() * GetColumns());

		for (size_t b = 0; b < GetBatches(); b++)
			for (size_t r = 0; r < GetRows(); r++)
				for (size_t c = 0; c < GetColumns(); c++)
				{
					float x = At(b, 0, r, c);

					// stable sigmoid (same wie forward!)
					float sig;
					if (x >= 0.0f)
					{
						float z = std::exp(-x);
						sig = 1.0f / (1.0f + z);
					}
					else
					{
						float z = std::exp(x);
						sig = z / (1.0f + z);
					}

					float t = Target.At(b, 0, r, c);

					grad.At(b, 0, r, c) = (sig - t) / N;
				}
		return grad;
	}



	int Label2ClassIndex() const
	{
		if (GetRows() == 1)// Sparse
			return (int)At(0, 0, 0, 0);
		// One-hot
		return (int)ArgMax(0, 0);
	}

	static Tensor4D Label2OneHotEncoding(const Tensor4D& Label, size_t NumClasses)
	{
		int label_ = (int)Label.At(0, 0, 0, 0);
		return OneHotEncoding(label_, NumClasses);
	}

	static Tensor4D OneHotEncoding(const int Label, size_t NumClasses)
	{
		Tensor4D result({ 1, 1, NumClasses, 1 });
		result.At(0, 0, Label, 0) = 1.0f;
		return result;
	}

	Tensor4D ApplyLabelSmoothing(size_t num_classes, float epsilon)
	{
		if (epsilon <= 0.0f)
			return *this;

		//const size_t num_classes = label.GetSize();

		const float off_value = epsilon / (float)(num_classes - 1);

		const float on_value = 1.0f - epsilon;

		Tensor4D result({ 1, 1, num_classes, 1 });

		for (size_t i = 0; i < num_classes; i++)
			result.At(0, 0, i, 0) = At(0, 0, i, 0) > 0.5f ? on_value : off_value;

		return result;
	}

	Tensor4D BatchNorm(Tensor4D* MeanOut = nullptr, Tensor4D* StdOut = nullptr) const
	{
		const float eps = 0.00001f;
		Tensor4D out({ GetBatches(), GetDepth(), GetRows(), GetColumns() });

		for (size_t d = 0; d < GetDepth(); d++)
			for (size_t r = 0; r < GetRows(); r++)
				for (size_t c = 0; c < GetColumns(); c++)
				{
					float sum = 0;

					for (size_t b = 0; b < GetBatches(); b++)
						sum += At(b, d, r, c);

					float mean = sum / ( (float)GetBatches() );

					sum = 0;

					for (size_t b = 0; b < GetBatches(); b++)
						sum += (At(b, d, r, c) - mean) * (At(b, d, r, c) - mean);

					float std = sqrtf(sum / (float)GetBatches() + eps);

					if (MeanOut)
						MeanOut->At(0, d, r, c) = mean;
					if (StdOut)
						StdOut->At(0, d, r, c)  = std;

					for (size_t b = 0; b < GetBatches(); b++)
						out.At(b, d, r, c) = (At(b, d, r, c) - mean) / std;
				}

		return out;
	}

	Tensor4D BatchNorm(const Tensor4D& MeanIn, const Tensor4D& StdIn) const
	{
		const float eps = 0.00001f;
		Tensor4D out({ GetBatches(), GetDepth(), GetRows(), GetColumns() });

		for (size_t b = 0; b < GetBatches(); b++)
			for (size_t d = 0; d < GetDepth(); d++)
				for (size_t r = 0; r < GetRows(); r++)
					for (size_t c = 0; c < GetColumns(); c++)					
						out.At(b, d, r, c) = (At(b, d, r, c) - MeanIn.At(0, d, r, c)) / StdIn.At(0, d, r, c);

		return out;
	}

	Tensor4D BatchNorm2D(Tensor4D* MeanOut = nullptr, Tensor4D* StdOut = nullptr) const
	{
		const float eps = 0.00001f;
		Tensor4D out({ GetBatches(), GetDepth(), GetRows(), GetColumns() });

		for (size_t d = 0; d < GetDepth(); d++)
		{
			float sum = 0;

			for (size_t b = 0; b < GetBatches(); b++)
				for (size_t r = 0; r < GetRows(); r++)
					for (size_t c = 0; c < GetColumns(); c++)
						sum += At(b, d, r, c);

			float mean = sum / ( ((float)GetBatches() * GetRows() * GetColumns()) );

			sum = 0;

			for (size_t b = 0; b < GetBatches(); b++)
				for (size_t r = 0; r < GetRows(); r++)
					for (size_t c = 0; c < GetColumns(); c++)
						sum += (At(b, d, r, c) - mean) * (At(b, d, r, c) - mean);

			float std = sqrtf(sum / ( ((float)GetBatches() * GetRows() * GetColumns()) ) + eps);

			if (MeanOut)
				MeanOut->At(0, d, 0, 0) = mean;
			if (StdOut)
				StdOut->At(0, d, 0, 0) = std;

			for (size_t b = 0; b < GetBatches(); b++)
				for (size_t r = 0; r < GetRows(); r++)
					for (size_t c = 0; c < GetColumns(); c++)
						out.At(b, d, r, c) = (At(b, d, r, c) - mean) / std;
			
		}

		return out;
	}

	Tensor4D BatchNorm2D(const Tensor4D& MeanIn, const Tensor4D& StdIn) const
	{
		const float eps = 0.00001f;
		Tensor4D out({ GetBatches(), GetDepth(), GetRows(), GetColumns() });

		for (size_t b = 0; b < GetBatches(); b++)
			for (size_t d = 0; d < GetDepth(); d++)
				for (size_t r = 0; r < GetRows(); r++)
					for (size_t c = 0; c < GetColumns(); c++)
						out.At(b, d, r, c) = (At(b, d, r, c) - MeanIn.At(0, d, 0, 0)) / StdIn.At(0, d, 0, 0);

		return out;
	}

	Tensor4D GlobalAveragePool2D()
	{
		Tensor4D out({ GetBatches(), GetDepth(), 1, 1 });

		for (size_t b = 0; b < GetBatches(); b++)
			for (size_t d = 0; d < GetDepth(); d++)
			{
				float sum = 0.0f;

				for (size_t r = 0; r < GetRows(); r++)
					for (size_t c = 0; c < GetColumns(); c++)
						sum += At(b, d, r, c);

				out.At(b, d, 0, 0) = sum / (float)(GetRows() * GetColumns());
			}

		return out;
	}

	inline Tensor4D operator+( const Tensor4D& rhs) const;
	inline void     operator+=(const Tensor4D& rhs);

	inline Tensor4D operator-( const Tensor4D& rhs) const;
	inline void     operator-=(const Tensor4D& rhs);

	inline Tensor4D operator*( const Tensor4D& rhs) const;
	inline void     operator*=(const Tensor4D& rhs);

	inline Tensor4D operator%(const Tensor4D& rhs) const;

	inline void ForEachIndex(std::function<void(size_t)> fn)
	{
		for (size_t b = 0; b < GetBatches(); b++)
			for (size_t d = 0; d < GetDepth(); d++)
				for (size_t r = 0; r < GetRows(); r++)
					for (size_t c = 0; c < GetColumns(); c++)
						fn(m_Shape.Index(b, d, r, c));
	}

private:
	Tensor4D(std::shared_ptr<Storage> Storage, const Shape& Shape, size_t Offset = 0) : m_Storage(Storage), m_Shape(Shape), m_Offset(Offset)
	{}

	/*Tensor4D(Storage* Storage, const std::vector<size_t>& Shape, const std::vector<size_t>& Strides, size_t Offset = 0)
		: m_Storage(Storage), m_Shape(Shape), m_Offset(Offset)
	{}*/	


	std::shared_ptr<Storage> m_Storage;
	Shape m_Shape;
	size_t m_Offset = 0;
};



inline bool Tensor4D_IsBroadcastCompatible(const Tensor4D::Shape& ShapeA, const Tensor4D::Shape& ShapeB)
{
	size_t aDim = ShapeA.Dim();
	size_t bDim = ShapeB.Dim();
	size_t maxDim = std::max(aDim, bDim);

	for (size_t i = 0; i < maxDim; i++)
	{
		size_t ad = (i < aDim) ? ShapeA[aDim - 1 - i] : 1;
		size_t bd = (i < bDim) ? ShapeB[bDim - 1 - i] : 1;

		if (ad != bd && ad != 1 && bd != 1)
			return false;
	}

	return true;
}



inline Tensor4D::Shape BroadcastedShape(const Tensor4D::Shape& a, const Tensor4D::Shape& b)
{
	Tensor4D::Shape out;

	for (int i = 0; i < 4; i++)
	{
		if (a.size[i] == b.size[i])
			out.size[i] = a.size[i];
		else if (a.size[i] == 1)
			out.size[i] = b.size[i];
		else if (b.size[i] == 1)
			out.size[i] = a.size[i];
		else
			throw std::runtime_error("Broadcast mismatch");
	}

	out.ComputeStrides();
	return out;
}



inline size_t BroadcastIndex(const Tensor4D::Shape& src, const Tensor4D::Shape& out, size_t idx)
{
	size_t b = (idx / (out.size[1] * out.size[2] * out.size[3])) % out.size[0];
	size_t d = (idx / (out.size[2] * out.size[3])) % out.size[1];
	size_t r = (idx / (out.size[3])) % out.size[2];
	size_t c = idx % out.size[3];

	size_t sb = (src.size[0] == 1) ? 0 : b;
	size_t sd = (src.size[1] == 1) ? 0 : d;
	size_t sr = (src.size[2] == 1) ? 0 : r;
	size_t sc = (src.size[3] == 1) ? 0 : c;

	return src.Index(sb, sd, sr, sc);
}



inline Tensor4D Tensor4D::operator+(const Tensor4D& rhs) const
{
	Shape outShape = BroadcastedShape(m_Shape, rhs.m_Shape);

	Tensor4D out(outShape);

	size_t total = outShape.ComputeSize();

	for (size_t idx = 0; idx < total; idx++)
	{
		size_t lhs_index = BroadcastIndex(m_Shape, outShape, idx);
		size_t rhs_index = BroadcastIndex(rhs.m_Shape, outShape, idx);

		out.Data()[idx] = Data()[lhs_index] + rhs.Data()[rhs_index];
	}

	return out;
}



inline void Tensor4D::operator+=(const Tensor4D& rhs)
{
	// Scalar case
	if (rhs.GetSize() == 1)
	{
		ForEachIndex([&](size_t index)
		{
			(*this)[index] += rhs[0];
		});

		return;
	}

	Shape outShape = BroadcastedShape(m_Shape, rhs.m_Shape);

	size_t total = outShape.ComputeSize();

	for (size_t idx = 0; idx < total; idx++)
	{
		size_t lhs_index = BroadcastIndex(m_Shape,     outShape, idx);
		size_t rhs_index = BroadcastIndex(rhs.m_Shape, outShape, idx);

		Data()[lhs_index] += rhs.Data()[rhs_index];
	}
}



inline Tensor4D Tensor4D::operator-(const Tensor4D& rhs) const
{
	Shape outShape = BroadcastedShape(m_Shape, rhs.m_Shape);

	Tensor4D out(outShape);

	size_t total = outShape.ComputeSize();

	for (size_t idx = 0; idx < total; idx++)
	{
		size_t lhs_index = BroadcastIndex(m_Shape,     outShape, idx);
		size_t rhs_index = BroadcastIndex(rhs.m_Shape, outShape, idx);

		out.Data()[idx] = Data()[lhs_index] - rhs.Data()[rhs_index];
	}

	return out;
}



inline void Tensor4D::operator-=(const Tensor4D& right)
{
	// Scalar case
	if (right.GetSize() == 1)
	{
		ForEachIndex([&](size_t index)
		{
			(*this)[index] -= right[0];
		});

		return;
	}

	if (GetShape() != right.GetShape())
		throw std::runtime_error("incompatible shapes");

	ForEachIndex([&](size_t index)
	{
		(*this)[index] -= right[index];
	});
}



static inline Tensor4D operator-(float s, const Tensor4D& t)
{
	Tensor4D out(t.GetShape());

	for (size_t b = 0; b < t.GetBatches(); b++)
		for (size_t d = 0; d < t.GetDepth(); d++)
			for (size_t r = 0; r < t.GetRows(); r++)
				for (size_t c = 0; c < t.GetColumns(); c++)
					out.At(b, d, r, c) = s - t.At(b, d, r, c);

	return out;
}



static inline Tensor4D operator*(float s, const Tensor4D &t)
{
	Tensor4D out(t.GetShape());

	for (size_t b = 0; b < t.GetBatches(); b++)
		for (size_t d = 0; d < t.GetDepth(); d++)
			for (size_t r = 0; r < t.GetRows(); r++)
				for (size_t c = 0; c < t.GetColumns(); c++)
					out.At(b, d, r, c) = t.At(b, d, r, c) * s;

	return out;
}



inline Tensor4D Tensor4D::operator*(const Tensor4D& rhs) const
{
	Shape outShape = BroadcastedShape(m_Shape, rhs.m_Shape);

	Tensor4D out(outShape);

	size_t total = outShape.ComputeSize();

	for (size_t idx = 0; idx < total; idx++)
	{
		size_t lhs_index = BroadcastIndex(m_Shape,     outShape, idx);
		size_t rhs_index = BroadcastIndex(rhs.m_Shape, outShape, idx);

		out.Data()[idx] = Data()[lhs_index] * rhs.Data()[rhs_index];
	}

	return out;
}



inline Tensor4D Tensor4D::operator%(const Tensor4D& rhs) const
{
	if (GetBatches() != rhs.GetBatches() && GetBatches() != 1 && rhs.GetBatches() != 1)
		throw std::runtime_error("Tensor4D::operator%() batch mismatch");

	if (GetDepth() != rhs.GetDepth() && GetDepth() != 1 && rhs.GetDepth() != 1)
		throw std::runtime_error("Tensor4D::operator%() depth mismatch");

	// Scalar case
	if (rhs.GetSize() == 1)
	{
		Tensor4D out({ GetBatches(), GetDepth(), GetRows(), rhs.GetColumns()});

		for (size_t b = 0; b < GetBatches(); b++)
			for (size_t d = 0; d < GetDepth(); d++)
				for (size_t i = 0; i < GetRows(); i++)
					for (size_t j = 0; j < rhs.GetColumns(); j++)
						out.At(b, d, i, j) = At(b, d, i, j) * rhs.Data()[0];

		return out;
	}

	if (GetColumns() != rhs.GetRows())
		throw std::runtime_error("Tensor4D::operator%() matrix dimension mismatch");

	size_t outB = std::max(GetBatches(), rhs.GetBatches());
	size_t outD = std::max(GetDepth(), rhs.GetDepth());

	Tensor4D out({ outB, outD, GetRows(), rhs.GetColumns() });

	for (size_t b = 0; b < outB; b++)
	{
		size_t lhsB = (GetBatches() == 1) ? 0 : b;
		size_t rhsB = (rhs.GetBatches() == 1) ? 0 : b;

		for (size_t d = 0; d < outD; d++)
		{
			size_t lhsD = (GetDepth() == 1) ? 0 : d;
			size_t rhsD = (rhs.GetDepth() == 1) ? 0 : d;

			for (size_t i = 0; i < GetRows(); i++)
				for (size_t j = 0; j < rhs.GetColumns(); j++)
				{
					float sum = 0.0f;

					for (size_t k = 0; k < GetColumns(); k++)
						sum += At(lhsB, lhsD, i, k) * rhs.At(rhsB, rhsD, k, j);

					out.At(b, d, i, j) = sum;
				}
		}
	}
	
	return out;
}