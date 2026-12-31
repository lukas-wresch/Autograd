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

	Storage(const Storage&) = delete;
	Storage& operator=(const Storage&) = delete;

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



class TensorView
{
public:
	TensorView(Storage* Storage, const std::vector<size_t>& Shape, const std::vector<size_t>& Strides, size_t Offset)
		: m_Storage(Storage), m_Shape(Shape), m_Strides(Strides), m_Offset(Offset)
	{}

	//TensorView(const TensorView& T) : m_Storage(new Storage(T.m_Storage->GetSize(), T.m_Storage->GetData())), m_Shape(T.m_Shape), m_Strides(T.m_Strides), m_Offset(T.m_Offset)
	//{}

	~TensorView()
	{
		//delete m_Storage;
		//m_Storage = nullptr;
	}

	void operator=(const TensorView& T)
	{
		m_Storage = T.m_Storage;
		m_Shape   = T.m_Shape;
		m_Strides = T.m_Strides;
		m_Offset  = T.m_Offset;
	}


	TensorView(TensorView&& T) noexcept : m_Storage(T.m_Storage), m_Shape(T.m_Shape), m_Strides(T.m_Strides), m_Offset(T.m_Offset)
	{
		T.m_Storage = nullptr;
		T.m_Shape   = {};
		T.m_Strides = {};
		T.m_Offset  = 0;
	}

	auto Shape() const { return m_Shape; }
	auto Strides() const { return m_Strides; }

	size_t Size() const
	{
		size_t s = 1;
		for (size_t i = 0; i < m_Shape.size(); i++)
			s *= m_Shape[i];
		return s;
	}

	void ComputeStrides()
	{
		size_t cur_stride = 1;
		for (size_t i = m_Shape.size() - 1; i >= 0; i--)
		{
			m_Strides[i] = cur_stride;
			cur_stride *= m_Shape[i];
		}
	}

	std::vector<size_t> BroadcastStrides(const std::vector<size_t>& outShape) const
	{
		std::vector<size_t> result(outShape.size(), 0);

		size_t ndimDiff = outShape.size() - m_Shape.size();

		for (size_t i = 0; i < m_Shape.size(); i++)
		{
			if (m_Shape[i] == 1)
				result[i + ndimDiff] = 0;
			else
				result[i + ndimDiff] = m_Strides[i];
		}

		return result;
	}

	void Reshape(const std::vector<size_t>& NewShape)
	{
		size_t newSize = 1;

		for (auto s : NewShape)
			newSize *= s;

		if (Size() != newSize)
			throw std::runtime_error("Reshape: size mismatch");

		m_Shape = NewShape;
		ComputeStrides();
	}

	float* Data()
	{
		if (m_Storage)
			return m_Storage->SetData() + m_Offset;
		return nullptr;
	}

	const float* Data() const
	{
		if (m_Storage)
			return m_Storage->GetData() + m_Offset;
		return nullptr;
	}

	inline size_t Offset(const std::vector<size_t>& idx) const
	{
		size_t offset = m_Offset;

		for (size_t i = 0; i < m_Shape.size(); i++)
			offset += idx[i] * m_Strides[i];

		return offset;
	}

	float At(const std::vector<size_t>& idx) const
	{
		if (idx.size() != m_Shape.size())
			throw std::runtime_error("dimension mismatch");

		size_t offset = m_Offset;

		size_t i = 0;
		for (auto it = idx.begin(); it != idx.end(); ++it, ++i)
		{
			if (*it >= m_Shape[i])
				throw std::out_of_range("index out of bounds");

			offset += (*it) * m_Strides[i];
		}

		return Data()[offset];
	}

	float& At(const std::vector<size_t>& idx)
	{
		if (idx.size() != m_Shape.size())
			throw std::runtime_error("index dimension mismatch");

		size_t offset = m_Offset;

		size_t i = 0;
		for (auto it = idx.begin(); it != idx.end(); ++it, ++i)
		{
			if (*it >= m_Shape[i])
				throw std::out_of_range("index out of bounds");

			offset += (*it) * m_Strides[i];
		}

		return Data()[offset];
	}

	void Transpose()
	{
		if (m_Shape.size() < 2)
			throw std::runtime_error("Transpose only valid for 2D tensors or more");

		std::swap(m_Shape[0], m_Shape[1]);
		std::swap(m_Strides[0], m_Strides[1]);
	}


private:
	Storage* m_Storage = nullptr;
	std::vector<size_t> m_Shape;
	std::vector<size_t> m_Strides;
	size_t m_Offset = 0;
};